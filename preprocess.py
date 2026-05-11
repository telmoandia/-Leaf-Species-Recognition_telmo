"""
Image preprocessing:
Steps:
1. charge & binarization
2. Segmentatin:
3. normalization
"""

import sys
import subprocess
import argparse
import textwrap
import numpy as np
import os
from pathlib import Path
import logging

# Delayed import of cv2 to allow helpful error handling and optional auto-install
cv2 = None

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LeafPreprocessor:
    """preprocessing class for leaf images."""
    
    def __init__(self, input_dir, output_dir, target_size=256, use_canny=False,
                 canny_threshold1=100, canny_threshold2=200, canny_kernel_size=5,
                 morph_kernel_size=5):
       
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.target_size = target_size
        self.use_canny = use_canny
        self.canny_threshold1 = canny_threshold1
        self.canny_threshold2 = canny_threshold2
        self.canny_kernel_size = canny_kernel_size
        self.morph_kernel_size = morph_kernel_size
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Preprocesador initialized:")
        logger.info(f"  Input: {self.input_dir}")
        logger.info(f"  Output: {self.output_dir}")
        logger.info(f"  Target size: {target_size}x{target_size}")
    
    def load_and_binarize(self, image_path):
        image_path = Path(image_path)
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Error with image: {image_path}")
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if self.use_canny:
            k = self.canny_kernel_size if self.canny_kernel_size % 2 == 1 else self.canny_kernel_size + 1
            blurred = cv2.GaussianBlur(gray, (k, k), 0)

            edges = cv2.Canny(blurred, self.canny_threshold1, self.canny_threshold2)

            mk = max(1, self.morph_kernel_size)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (mk, mk))
            edges_dilated = cv2.dilate(edges, kernel, iterations=1)

            contours, _ = cv2.findContours(edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) == 0:
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                logger.info(f"Canny didn't find contours in {image_path.name}; using Otsu")
            else:
                largest = max(contours, key=cv2.contourArea)
                binary = np.zeros_like(gray)
                cv2.drawContours(binary, [largest], -1, 255, -1)
                logger.debug(f"Canny found contour in {image_path.name}, area={cv2.contourArea(largest):.1f}")

            return img, binary

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        return img, binary
    
    def segment_leaf(self, binary_img):
      
        contours, _ = cv2.findContours(
            binary_img, 
            cv2.RETR_TREE, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if len(contours) == 0:
            raise ValueError("No contours found in the image")
        
        largest_contour = max(contours, key=cv2.contourArea)
        
        segmented = np.zeros_like(binary_img)
        cv2.drawContours(segmented, [largest_contour], 0, 255, -1)
        
        return segmented, largest_contour
    
    def normalize_size(self, segmented_img, contour):
        
        x, y, w, h = cv2.boundingRect(contour)
        
        leaf_region = segmented_img[y:y+h, x:x+w]
        
        normalized = cv2.resize(
            leaf_region, 
            (self.target_size, self.target_size),
            interpolation=cv2.INTER_CUBIC
        )
        
        return normalized
    
    def process_image(self, image_path):
       
        try:
            original, binary = self.load_and_binarize(image_path)
            
            segmented, contour = self.segment_leaf(binary)
            
            normalized = self.normalize_size(segmented, contour)
            
            return normalized
        
        except Exception as e:
            logger.warning(f"Error processing {image_path}: {str(e)}")
            return None
    
    def process_dataset(self, extensions=['.jpg', '.png', '.JPG', '.PNG']):
        
        stats = {
            'total': 0,
            'success': 0,
            'failed': 0,
            'errors': []
        }
        
        image_files = []
        for ext in extensions:
            image_files.extend(self.input_dir.glob(f'*{ext}'))
        
        if len(image_files) == 0:
            logger.warning(f"No images found in {self.input_dir}")
            return stats
        
        logger.info(f"Found {len(image_files)} images to process")
        
        for i, image_path in enumerate(image_files, 1):
            stats['total'] += 1
            
            logger.info(f"[{i}/{len(image_files)}] Processing: {image_path.name}")
            
            processed = self.process_image(image_path)
            
            if processed is not None:
                output_path = self.output_dir / image_path.stem / '_processed.png'
                output_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(output_path), processed)
                stats['success'] += 1
            else:
                stats['failed'] += 1
                stats['errors'].append(str(image_path.name))
        
        logger.info("\n" + "="*60)
        logger.info("summary OF THE PREPROCESSING")
        logger.info("="*60)
        logger.info(f"Total de imágenes: {stats['total']}")
        logger.info(f"Procesadas exitosamente: {stats['success']}")
        logger.info(f"Fallos: {stats['failed']}")
        
        if stats['errors']:
            logger.warning(f"Imágenes con error: {', '.join(stats['errors'][:5])}")
            if len(stats['errors']) > 5:
                logger.warning(f"... y {len(stats['errors']) - 5} más")
        
        return stats


def main():
    parser = argparse.ArgumentParser(description='Preprocesamiento del dataset Flavia')
    parser.add_argument('--input-dir', type=str, default=None, help='Directorio de imágenes crudas')
    parser.add_argument('--output-dir', type=str, default=None, help='Directorio de salida procesada')
    parser.add_argument('--no-canny', action='store_true', help='Deshabilitar Canny (usar Otsu)')
    parser.add_argument('--install-deps', action='store_true', help='Intentar instalar dependencias (opencv-python) via pip')
    args = parser.parse_args()

    # Intentar importar cv2; si falla, y --install-deps está presente, intentar instalar
    global cv2
    try:
        import cv2 as _cv2
        cv2 = _cv2
    except Exception:
        cv2 = None
        if args.install_deps:
            logger.info('Intentando instalar dependencias con pip...')
            try:
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'opencv-python'])
                import cv2 as _cv2
                cv2 = _cv2
                logger.info('Instalación de opencv-python completada correctamente.')
            except Exception as e:
                logger.error('Fallo al instalar opencv-python: %s', e)
        if cv2 is None:
            msg = textwrap.dedent(f"""
            ERROR: La librería 'cv2' (OpenCV) no está instalada para este intérprete:
              {sys.executable}

            Para instalarla ejecuta (recomendado desde Powershell):
              {sys.executable} -m pip install --upgrade pip
              {sys.executable} -m pip install opencv-python

            O instalar todas las dependencias del proyecto:
              {sys.executable} -m pip install -r "{Path(__file__).parent.parent / 'requirements.txt'}"

            También puedes ejecutar este mismo script con la opción --install-deps para que intente
            instalar OpenCV automáticamente (requiere permisos y conexión a internet):
              python preprocessing/preprocess.py --install-deps
            """)
            logger.error(msg)
            sys.exit(1)

    PROJECT_ROOT = Path(__file__).parent.parent
    INPUT_DIR = PROJECT_ROOT / 'data' / 'flavia_raw'
    OUTPUT_DIR = PROJECT_ROOT / 'output' / 'flavia_processed'
    # Allow CLI overrides
    if args.input_dir:
        INPUT_DIR = Path(args.input_dir)
    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)

    use_canny = not args.no_canny

    preprocessor = LeafPreprocessor(
        input_dir=str(INPUT_DIR),
        output_dir=str(OUTPUT_DIR),
        target_size=256,
        use_canny=use_canny,
        canny_threshold1=70,
        canny_threshold2=200,
        canny_kernel_size=5,
        morph_kernel_size=5
    )
    
    stats = preprocessor.process_dataset()
    
    logger.info("\n")
    logger.info("Estructura de salida:")
    logger.info(f"  {OUTPUT_DIR}")
    logger.info(f"    └── [nombr_imagen]_processed.png")


if __name__ == '__main__':
    main()
