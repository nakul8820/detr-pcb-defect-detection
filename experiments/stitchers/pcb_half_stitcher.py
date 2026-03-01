"""
PCB Image Stitcher - Cut & Combine Version
Cuts two images in half and stitches different halves together
Creates 300 mixed images with 2 different defect classes
"""

import os
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from xml.dom import minidom
import random
from pathlib import Path
from tqdm import tqdm


class PCBHalfStitcher:
    """
    Cut images in half and combine different halves
    
    Example:
        Image A (mouse_bite) → Cut in half → Left half A
        Image B (spur)       → Cut in half → Right half B
        Result: [Left half A | Right half B] = Mixed image with 2 classes
    """
    
    def __init__(self, root_dir, target_size=2000, min_box_size=15):
        """
        Args:
            root_dir: Base directory with 'images' and 'Annotations'
            target_size: Final size of mixed images (default: 2000x2000)
            min_box_size: Minimum size for boxes at cut boundary (default: 15px)
        """
        self.root_dir = root_dir
        self.target_size = target_size
        self.min_box_size = min_box_size
        
        # Paths
        self.images_dir = os.path.join(root_dir, 'images')
        self.annotations_dir = os.path.join(root_dir, 'Annotations')
        
        # Output directories
        self.mixed_images_dir = os.path.join(self.images_dir, 'mixed')
        self.mixed_annotations_dir = os.path.join(self.annotations_dir, 'mixed')
        
        os.makedirs(self.mixed_images_dir, exist_ok=True)
        os.makedirs(self.mixed_annotations_dir, exist_ok=True)
        
        print(f"✓ Output directories created:")
        print(f"  Images: {self.mixed_images_dir}")
        print(f"  Annotations: {self.mixed_annotations_dir}")
        
        # Collect samples
        self.samples = self._collect_samples()
        print(f"✓ Found {len(self.samples)} source images\n")
    
    def _collect_samples(self):
        """Collect all image-XML pairs"""
        samples = []
        
        for root, dirs, files in os.walk(self.annotations_dir):
            if 'mixed' in root:
                continue
            
            for file in sorted(files):
                if not file.endswith('.xml'):
                    continue
                
                xml_path = os.path.join(root, file)
                rel_path = os.path.relpath(xml_path, self.annotations_dir)
                
                # Try multiple extensions
                img_path = None
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                    test_path = os.path.join(self.images_dir, rel_path).replace('.xml', ext)
                    if os.path.exists(test_path):
                        img_path = test_path
                        break
                
                if img_path:
                    samples.append({
                        'image_path': img_path,
                        'xml_path': xml_path
                    })
        
        return samples
    
    def _parse_xml(self, xml_path):
        """Parse XML and extract boxes and labels"""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        depth = int(size.find('depth').text) if size.find('depth') is not None else 3
        
        objects = []
        for obj in root.findall('object'):
            # Handle both <n> and <name> tags
            name_elem = obj.find('n')
            if name_elem is None:
                name_elem = obj.find('name')
            
            if name_elem is None:
                continue
            
            name = name_elem.text.lower().strip()
            
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)
            
            objects.append({
                'name': name,
                'bbox': [xmin, ymin, xmax, ymax]
            })
        
        return {
            'width': width,
            'height': height,
            'depth': depth,
            'objects': objects
        }
    
    def _cut_and_combine_horizontal(self, img1, img2, boxes1, boxes2, labels1, labels2,
                                   original_size1, original_size2):
        """
        Cut images in half horizontally and combine:
        [Left half of img1 | Right half of img2]
        
        Args:
            img1, img2: Source images
            boxes1, boxes2: Bounding boxes for each image
            labels1, labels2: Labels for each image
            original_size1, original_size2: (width, height) of original images
        
        Returns:
            combined_image, combined_boxes, combined_labels
        """
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # Cut both images in half (vertically down the middle)
        mid1 = w1 // 2  # Middle of first image
        mid2 = w2 // 2  # Middle of second image
        
        left_half = img1[:, :mid1]    # Left half of image 1
        right_half = img2[:, mid2:]   # Right half of image 2
        
        # Resize halves to same height (target_size)
        left_half_resized = cv2.resize(left_half, (self.target_size // 2, self.target_size))
        right_half_resized = cv2.resize(right_half, (self.target_size // 2, self.target_size))
        
        # Combine horizontally
        combined_image = np.hstack([left_half_resized, right_half_resized])
        
        # Process boxes from left half (image 1)
        combined_boxes = []
        combined_labels = []
        
        scale_x1 = (self.target_size // 2) / mid1
        scale_y1 = self.target_size / h1
        
        for box, label in zip(boxes1, labels1):
            xmin, ymin, xmax, ymax = box
            
            # Only keep boxes that are in the left half
            if xmin >= mid1:
                continue  # Box is in right half, skip it
            
            # Scale to new size
            new_xmin = xmin * scale_x1
            new_ymin = ymin * scale_y1
            new_xmax = min(xmax * scale_x1, self.target_size // 2)  # Clip at middle
            new_ymax = ymax * scale_y1
            
            # If box crosses the cut line, adjust
            if xmax > mid1:
                # Box is cut by the middle line
                new_xmax = self.target_size // 2
                
                # Check if resulting box is too small
                width = new_xmax - new_xmin
                if width < self.min_box_size:
                    # Extend left to meet minimum
                    new_xmin = max(0, new_xmax - self.min_box_size)
            
            # Validate box size
            width = new_xmax - new_xmin
            height = new_ymax - new_ymin
            
            if width >= self.min_box_size and height >= self.min_box_size:
                combined_boxes.append([new_xmin, new_ymin, new_xmax, new_ymax])
                combined_labels.append(label)
        
        # Process boxes from right half (image 2)
        scale_x2 = (self.target_size // 2) / (w2 - mid2)
        scale_y2 = self.target_size / h2
        offset_x = self.target_size // 2  # Offset for right half
        
        for box, label in zip(boxes2, labels2):
            xmin, ymin, xmax, ymax = box
            
            # Only keep boxes that are in the right half
            if xmax <= mid2:
                continue  # Box is in left half, skip it
            
            # Adjust coordinates to be relative to right half start
            rel_xmin = max(0, xmin - mid2)
            rel_xmax = xmax - mid2
            
            # Scale to new size
            new_xmin = rel_xmin * scale_x2 + offset_x
            new_ymin = ymin * scale_y2
            new_xmax = rel_xmax * scale_x2 + offset_x
            new_ymax = ymax * scale_y2
            
            # If box crosses the cut line, adjust
            if xmin < mid2:
                # Box is cut by the middle line
                new_xmin = offset_x
                
                # Check if resulting box is too small
                width = new_xmax - new_xmin
                if width < self.min_box_size:
                    # Extend right to meet minimum
                    new_xmax = min(self.target_size, offset_x + self.min_box_size)
            
            # Validate box size
            width = new_xmax - new_xmin
            height = new_ymax - new_ymin
            
            if width >= self.min_box_size and height >= self.min_box_size:
                combined_boxes.append([new_xmin, new_ymin, new_xmax, new_ymax])
                combined_labels.append(label)
        
        return combined_image, combined_boxes, combined_labels
    
    def _cut_and_combine_vertical(self, img1, img2, boxes1, boxes2, labels1, labels2,
                                  original_size1, original_size2):
        """
        Cut images in half vertically and combine:
        [Top half of img1]
        [Bottom half of img2]
        
        Args:
            img1, img2: Source images
            boxes1, boxes2: Bounding boxes
            labels1, labels2: Labels
            original_size1, original_size2: Original sizes
        
        Returns:
            combined_image, combined_boxes, combined_labels
        """
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # Cut both images in half (horizontally across the middle)
        mid1 = h1 // 2  # Middle of first image
        mid2 = h2 // 2  # Middle of second image
        
        top_half = img1[:mid1, :]      # Top half of image 1
        bottom_half = img2[mid2:, :]   # Bottom half of image 2
        
        # Resize halves to same width (target_size)
        top_half_resized = cv2.resize(top_half, (self.target_size, self.target_size // 2))
        bottom_half_resized = cv2.resize(bottom_half, (self.target_size, self.target_size // 2))
        
        # Combine vertically
        combined_image = np.vstack([top_half_resized, bottom_half_resized])
        
        # Process boxes from top half (image 1)
        combined_boxes = []
        combined_labels = []
        
        scale_x1 = self.target_size / w1
        scale_y1 = (self.target_size // 2) / mid1
        
        for box, label in zip(boxes1, labels1):
            xmin, ymin, xmax, ymax = box
            
            # Only keep boxes in the top half
            if ymin >= mid1:
                continue  # Box is in bottom half, skip it
            
            # Scale to new size
            new_xmin = xmin * scale_x1
            new_ymin = ymin * scale_y1
            new_xmax = xmax * scale_x1
            new_ymax = min(ymax * scale_y1, self.target_size // 2)  # Clip at middle
            
            # If box crosses the cut line, adjust
            if ymax > mid1:
                # Box is cut by the middle line
                new_ymax = self.target_size // 2
                
                # Check if resulting box is too small
                height = new_ymax - new_ymin
                if height < self.min_box_size:
                    # Extend up to meet minimum
                    new_ymin = max(0, new_ymax - self.min_box_size)
            
            # Validate box size
            width = new_xmax - new_xmin
            height = new_ymax - new_ymin
            
            if width >= self.min_box_size and height >= self.min_box_size:
                combined_boxes.append([new_xmin, new_ymin, new_xmax, new_ymax])
                combined_labels.append(label)
        
        # Process boxes from bottom half (image 2)
        scale_x2 = self.target_size / w2
        scale_y2 = (self.target_size // 2) / (h2 - mid2)
        offset_y = self.target_size // 2  # Offset for bottom half
        
        for box, label in zip(boxes2, labels2):
            xmin, ymin, xmax, ymax = box
            
            # Only keep boxes in the bottom half
            if ymax <= mid2:
                continue  # Box is in top half, skip it
            
            # Adjust coordinates to be relative to bottom half start
            rel_ymin = max(0, ymin - mid2)
            rel_ymax = ymax - mid2
            
            # Scale to new size
            new_xmin = xmin * scale_x2
            new_ymin = rel_ymin * scale_y2 + offset_y
            new_xmax = xmax * scale_x2
            new_ymax = rel_ymax * scale_y2 + offset_y
            
            # If box crosses the cut line, adjust
            if ymin < mid2:
                # Box is cut by the middle line
                new_ymin = offset_y
                
                # Check if resulting box is too small
                height = new_ymax - new_ymin
                if height < self.min_box_size:
                    # Extend down to meet minimum
                    new_ymax = min(self.target_size, offset_y + self.min_box_size)
            
            # Validate box size
            width = new_xmax - new_xmin
            height = new_ymax - new_ymin
            
            if width >= self.min_box_size and height >= self.min_box_size:
                combined_boxes.append([new_xmin, new_ymin, new_xmax, new_ymax])
                combined_labels.append(label)
        
        return combined_image, combined_boxes, combined_labels
    
    def _create_xml_annotation(self, filename, width, height, depth, boxes, labels):
        """Create XML annotation matching your format"""
        annotation = ET.Element('annotation')
        
        folder = ET.SubElement(annotation, 'folder')
        folder.text = 'mixed'
        
        filename_elem = ET.SubElement(annotation, 'filename')
        filename_elem.text = filename
        
        path_elem = ET.SubElement(annotation, 'path')
        path_elem.text = os.path.join(self.mixed_images_dir, filename)
        
        source = ET.SubElement(annotation, 'source')
        database = ET.SubElement(source, 'database')
        database.text = 'Unknown'
        
        size = ET.SubElement(annotation, 'size')
        width_elem = ET.SubElement(size, 'width')
        width_elem.text = str(width)
        height_elem = ET.SubElement(size, 'height')
        height_elem.text = str(height)
        depth_elem = ET.SubElement(size, 'depth')
        depth_elem.text = str(depth)
        
        segmented = ET.SubElement(annotation, 'segmented')
        segmented.text = '0'
        
        for box, label in zip(boxes, labels):
            obj = ET.SubElement(annotation, 'object')
            
            n = ET.SubElement(obj, 'n')
            n.text = label
            
            pose = ET.SubElement(obj, 'pose')
            pose.text = 'Unspecified'
            
            truncated = ET.SubElement(obj, 'truncated')
            truncated.text = '0'
            
            difficult = ET.SubElement(obj, 'difficult')
            difficult.text = '0'
            
            bndbox = ET.SubElement(obj, 'bndbox')
            
            xmin = ET.SubElement(bndbox, 'xmin')
            xmin.text = str(int(round(box[0])))
            
            ymin = ET.SubElement(bndbox, 'ymin')
            ymin.text = str(int(round(box[1])))
            
            xmax = ET.SubElement(bndbox, 'xmax')
            xmax.text = str(int(round(box[2])))
            
            ymax = ET.SubElement(bndbox, 'ymax')
            ymax.text = str(int(round(box[3])))
        
        rough_string = ET.tostring(annotation, encoding='utf-8')
        reparsed = minidom.parseString(rough_string)
        pretty_xml = reparsed.toprettyxml(indent="\t")
        
        lines = pretty_xml.split('\n')[1:]
        pretty_xml = '\n'.join([line for line in lines if line.strip()])
        
        return pretty_xml
    
    def create_mixed_image(self, sample1, sample2, cut_mode='horizontal', output_index=0):
        """
        Cut two images in half and combine them
        
        Args:
            sample1: First image sample
            sample2: Second image sample
            cut_mode: 'horizontal' or 'vertical'
            output_index: Output file index
        
        Returns:
            dict with info about created image
        """
        # Read images
        img1 = cv2.imread(sample1['image_path'])
        if img1 is None:
            raise ValueError(f"Failed to read: {sample1['image_path']}")
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        
        img2 = cv2.imread(sample2['image_path'])
        if img2 is None:
            raise ValueError(f"Failed to read: {sample2['image_path']}")
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
        
        # Parse annotations
        ann1 = self._parse_xml(sample1['xml_path'])
        ann2 = self._parse_xml(sample2['xml_path'])
        
        boxes1 = [obj['bbox'] for obj in ann1['objects']]
        labels1 = [obj['name'] for obj in ann1['objects']]
        
        boxes2 = [obj['bbox'] for obj in ann2['objects']]
        labels2 = [obj['name'] for obj in ann2['objects']]
        
        # Cut and combine
        if cut_mode == 'horizontal':
            combined_img, combined_boxes, combined_labels = self._cut_and_combine_horizontal(
                img1, img2, boxes1, boxes2, labels1, labels2,
                (ann1['width'], ann1['height']),
                (ann2['width'], ann2['height'])
            )
        else:  # vertical
            combined_img, combined_boxes, combined_labels = self._cut_and_combine_vertical(
                img1, img2, boxes1, boxes2, labels1, labels2,
                (ann1['width'], ann1['height']),
                (ann2['width'], ann2['height'])
            )
        
        # Create output filenames
        output_filename = f'mixed_{output_index:05d}.jpg'
        output_xml_filename = f'mixed_{output_index:05d}.xml'
        
        # Save image
        output_image_path = os.path.join(self.mixed_images_dir, output_filename)
        combined_img_bgr = cv2.cvtColor(combined_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_image_path, combined_img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Create and save XML
        h, w = combined_img.shape[:2]
        xml_content = self._create_xml_annotation(
            output_filename, w, h, 3,
            combined_boxes, combined_labels
        )
        
        output_xml_path = os.path.join(self.mixed_annotations_dir, output_xml_filename)
        with open(output_xml_path, 'w', encoding='utf-8') as f:
            f.write(xml_content)
        
        return {
            'output_image': output_image_path,
            'output_xml': output_xml_path,
            'source1': os.path.basename(sample1['image_path']),
            'source2': os.path.basename(sample2['image_path']),
            'mode': cut_mode,
            'num_objects': len(combined_boxes),
            'classes': list(set(combined_labels))
        }
    
    def generate_mixed_dataset(self, num_samples=300, cut_modes=['horizontal', 'vertical'],
                               random_seed=42):
        """
        Generate 300 mixed images by cutting and combining
        
        Args:
            num_samples: Number of mixed images to create
            cut_modes: Cut modes to use
            random_seed: Random seed
        
        Returns:
            list of created sample info
        """
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        print(f"\n{'='*70}")
        print(f"  Creating {num_samples} Mixed Images (Cut & Combine)")
        print(f"{'='*70}")
        print(f"Source images: {len(self.samples)}")
        print(f"Output size: {self.target_size}x{self.target_size}")
        print(f"Method: Cut images in half, combine different halves")
        print(f"Min box size at cut: {self.min_box_size}px")
        print(f"Cut modes: {cut_modes}\n")
        
        mixed_samples = []
        failed = 0
        
        for i in tqdm(range(num_samples), desc="Creating mixed images"):
            # Pick two different images
            sample1, sample2 = random.sample(self.samples, 2)
            
            # Random cut mode
            cut_mode = random.choice(cut_modes)
            
            try:
                result = self.create_mixed_image(sample1, sample2, cut_mode, i)
                mixed_samples.append(result)
            except Exception as e:
                print(f"\n⚠️  Error on sample {i}: {e}")
                failed += 1
        
        print(f"\n{'='*70}")
        print(f"  Complete!")
        print(f"{'='*70}")
        print(f"✓ Created: {len(mixed_samples)} mixed images")
        print(f"✗ Failed: {failed}")
        print(f"✓ Location: {self.mixed_images_dir}\n")
        
        self._print_stats(mixed_samples)
        
        return mixed_samples
    
    def _print_stats(self, mixed_samples):
        """Print statistics"""
        if not mixed_samples:
            return
        
        mode_counts = {}
        class_counts = {}
        total_objects = 0
        
        for sample in mixed_samples:
            mode_counts[sample['mode']] = mode_counts.get(sample['mode'], 0) + 1
            total_objects += sample['num_objects']
            for cls in sample['classes']:
                class_counts[cls] = class_counts.get(cls, 0) + 1
        
        print("📊 Statistics:")
        print(f"   Total mixed images: {len(mixed_samples)}")
        print(f"   Total objects: {total_objects}")
        print(f"   Avg objects/image: {total_objects/len(mixed_samples):.2f}\n")
        
        print("   Cut modes:")
        for mode, count in mode_counts.items():
            print(f"   - {mode}: {count} ({100*count/len(mixed_samples):.1f}%)\n")
        
        print("   Classes present:")
        for cls, count in sorted(class_counts.items()):
            print(f"   - {cls}: {count} images ({100*count/len(mixed_samples):.1f}%)")
        print()


def visualize_mixed_image(image_path, xml_path, output_path='visualization.jpg'):
    """Visualize mixed image with boxes and cut line"""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    fig, ax = plt.subplots(1, figsize=(12, 12))
    ax.imshow(img)
    
    colors = {
        'missing_hole': '#FF0000',
        'mouse_bite': '#00FF00',
        'open_circuit': '#0000FF',
        'short': '#FFFF00',
        'spur': '#FF00FF',
        'spurious_copper': '#00FFFF'
    }
    
    for obj in root.findall('object'):
        name_elem = obj.find('n')
        if name_elem is None:
            name_elem = obj.find('name')
        name = name_elem.text if name_elem is not None else 'unknown'
        
        bbox = obj.find('bndbox')
        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)
        
        width = xmax - xmin
        height = ymax - ymin
        
        rect = patches.Rectangle(
            (xmin, ymin), width, height,
            linewidth=2,
            edgecolor=colors.get(name, 'white'),
            facecolor='none'
        )
        ax.add_patch(rect)
        
        ax.text(
            xmin, ymin - 5,
            f'{name} ({width}x{height}px)',
            color='white',
            fontsize=9,
            bbox=dict(facecolor=colors.get(name, 'black'), alpha=0.7, pad=2)
        )
    
    # Draw cut line in the middle
    h, w = img.shape[:2]
    if w == h:  # Square image means it was cut and combined
        # Draw vertical line in middle (horizontal cut)
        ax.axvline(x=w//2, color='red', linestyle='--', linewidth=3, 
                   alpha=0.7, label='Cut Line')
        ax.text(w//2, 50, 'CUT LINE', color='red', fontsize=12,
               ha='center', bbox=dict(facecolor='white', alpha=0.8))
    
    ax.legend(loc='upper right')
    ax.axis('off')
    ax.set_title('Mixed Image: Two Halves Combined', fontsize=14, pad=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()


# ==============================================================================
# MAIN SCRIPT
# ==============================================================================

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("  PCB MIXED IMAGE GENERATOR - Cut & Combine Method")
    print("="*70)
    print("  Cuts images in half and combines different halves")
    print("  Creates 300 images with 2 different defect classes each")
    print("="*70 + "\n")
    
    # Configuration
    ROOT_DIR = '/Users/nakulpatel/Desktop/CNN + Transformer/PCB_DATASET'
    TARGET_SIZE = 2000
    NUM_MIXED = 300
    MIN_BOX_SIZE = 15
    
    # Create stitcher
    stitcher = PCBHalfStitcher(
        root_dir=ROOT_DIR,
        target_size=TARGET_SIZE,
        min_box_size=MIN_BOX_SIZE
    )
    
    # Generate 300 mixed images
    mixed_samples = stitcher.generate_mixed_dataset(
        num_samples=NUM_MIXED,
        cut_modes=['horizontal', 'vertical'],
        random_seed=42
    )
    
    # Visualize first 5
    print("\n📸 Creating visualizations...")
    for i in range(min(5, len(mixed_samples))):
        sample = mixed_samples[i]
        visualize_mixed_image(
            sample['output_image'],
            sample['output_xml'],
            output_path=f'mixed_viz_{i:03d}.jpg'
        )
    
    print(f"\n{'='*70}")
    print("  ✅ DONE!")
    print(f"{'='*70}")
    print(f"  Created: {len(mixed_samples)} mixed images")
    print(f"  Each image has halves from 2 different source images")
    print(f"  Location: {stitcher.mixed_images_dir}")
    print(f"{'='*70}\n")
