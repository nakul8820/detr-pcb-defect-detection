"""
PCB Image Stitcher - Advanced Version
Creates 300 mixed images from 650 source images
Handles bounding boxes at stitch boundaries with 15px minimum size
"""

import os
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from xml.dom import minidom
import random
from pathlib import Path
from tqdm import tqdm
import shutil
from typing import List, Tuple, Dict

class PCBImageStitcherAdvanced:
    """
    Advanced stitcher for PCB defect detection dataset
    
    Features:
    - Handles bounding boxes at stitch boundaries
    - Ensures minimum 15px size for partial boxes
    - Creates exactly 300 mixed images
    - Supports your XML format with <n> tags
    """
    
    def __init__(self, root_dir, target_size=2000, min_box_size=15):
        """
        Args:
            root_dir: Base directory containing 'images' and 'Annotations' folders
            target_size: Size to resize each image before stitching (default: 2000x2000)
            min_box_size: Minimum width/height for boxes at boundaries (default: 15px)
        """
        self.root_dir = root_dir
        self.target_size = target_size
        self.min_box_size = min_box_size  # Minimum 15 pixels for cut boxes
        
        # Paths
        self.images_dir = os.path.join(root_dir, 'images')
        self.annotations_dir = os.path.join(root_dir, 'Annotations')
        
        # Create output directories
        self.mixed_images_dir = os.path.join(self.images_dir, 'mixed')
        self.mixed_annotations_dir = os.path.join(self.annotations_dir, 'mixed')
        
        os.makedirs(self.mixed_images_dir, exist_ok=True)
        os.makedirs(self.mixed_annotations_dir, exist_ok=True)
        
        print(f"✓ Output directories created:")
        print(f"  Images: {self.mixed_images_dir}")
        print(f"  Annotations: {self.mixed_annotations_dir}")
        
        # Collect all existing samples
        self.samples = self._collect_samples()
        print(f"✓ Found {len(self.samples)} existing image-annotation pairs")
        
        # PCB defect classes
        self.defect_classes = [
            'missing_hole',
            'mouse_bite',
            'open_circuit',
            'short',
            'spur',
            'spurious_copper'
        ]
    
    def _collect_samples(self):
        """Collect all image-XML pairs from the dataset"""
        samples = []
        
        # Walk through annotations directory
        for root, dirs, files in os.walk(self.annotations_dir):
            # Skip the mixed folder
            if 'mixed' in root:
                continue
            
            for file in sorted(files):
                if not file.endswith('.xml'):
                    continue
                
                xml_path = os.path.join(root, file)
                
                # Find corresponding image
                rel_path = os.path.relpath(xml_path, self.annotations_dir)
                
                # Try multiple extensions
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                    img_path = os.path.join(self.images_dir, rel_path).replace('.xml', ext)
                    if os.path.exists(img_path):
                        samples.append({
                            'image_path': img_path,
                            'xml_path': xml_path,
                            'image_name': os.path.basename(img_path),
                            'xml_name': os.path.basename(xml_path)
                        })
                        break
        
        return samples
    
    def _parse_xml(self, xml_path):
        """
        Parse XML annotation file (handles your format with <n> tags)
        
        Returns:
            dict: Contains image info and list of objects with bboxes and labels
        """
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Get image dimensions
        size_elem = root.find('size')
        width = int(size_elem.find('width').text)
        height = int(size_elem.find('height').text)
        depth_elem = size_elem.find('depth')
        depth = int(depth_elem.text) if depth_elem is not None else 3
        
        # Get objects (defects)
        objects = []
        for obj in root.findall('object'):
            # Handle both <n> and <name> tags (your dataset uses <n>)
            name_elem = obj.find('n')
            if name_elem is None:
                name_elem = obj.find('name')
            
            if name_elem is None:
                continue
            
            name = name_elem.text.lower().strip()
            
            bbox_elem = obj.find('bndbox')
            xmin = float(bbox_elem.find('xmin').text)
            ymin = float(bbox_elem.find('ymin').text)
            xmax = float(bbox_elem.find('xmax').text)
            ymax = float(bbox_elem.find('ymax').text)
            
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
    
    def _resize_image_and_boxes(self, image, boxes, original_width, original_height):
        """
        Resize image to target size and adjust bounding boxes
        
        Args:
            image: Input image
            boxes: List of bounding boxes [xmin, ymin, xmax, ymax]
            original_width: Original image width
            original_height: Original image height
        
        Returns:
            resized_image: Resized image
            scaled_boxes: Adjusted bounding boxes
        """
        # Resize image
        resized_image = cv2.resize(image, (self.target_size, self.target_size))
        
        # Calculate scaling factors
        scale_x = self.target_size / original_width
        scale_y = self.target_size / original_height
        
        # Scale bounding boxes
        scaled_boxes = []
        for box in boxes:
            xmin, ymin, xmax, ymax = box
            
            # Apply scaling
            new_xmin = xmin * scale_x
            new_ymin = ymin * scale_y
            new_xmax = xmax * scale_x
            new_ymax = ymax * scale_y
            
            # Ensure boxes are within bounds
            new_xmin = max(0, min(new_xmin, self.target_size))
            new_ymin = max(0, min(new_ymin, self.target_size))
            new_xmax = max(0, min(new_xmax, self.target_size))
            new_ymax = max(0, min(new_ymax, self.target_size))
            
            # Keep valid boxes
            if new_xmax > new_xmin and new_ymax > new_ymin:
                scaled_boxes.append([new_xmin, new_ymin, new_xmax, new_ymax])
        
        return resized_image, scaled_boxes
    
    def _is_box_at_boundary(self, box, boundary_position, boundary_type='vertical', 
                           threshold=50):
        """
        Check if a bounding box is near the stitch boundary
        
        Args:
            box: [xmin, ymin, xmax, ymax]
            boundary_position: Position of the boundary (e.g., target_size for vertical split)
            boundary_type: 'vertical' or 'horizontal'
            threshold: Pixels from boundary to consider (default: 50px)
        
        Returns:
            bool: True if box is near boundary
        """
        xmin, ymin, xmax, ymax = box
        
        if boundary_type == 'vertical':
            # Check if box crosses or is near vertical boundary
            return (xmin < boundary_position + threshold and 
                    xmax > boundary_position - threshold)
        else:  # horizontal
            # Check if box crosses or is near horizontal boundary
            return (ymin < boundary_position + threshold and 
                    ymax > boundary_position - threshold)
    
    def _adjust_boundary_box(self, box, boundary_position, boundary_type='vertical'):
        """
        Adjust bounding box that's cut by the stitch boundary
        Ensures minimum 15px size as requested
        
        Args:
            box: [xmin, ymin, xmax, ymax]
            boundary_position: Position of boundary
            boundary_type: 'vertical' or 'horizontal'
        
        Returns:
            adjusted_box or None if box should be discarded
        """
        xmin, ymin, xmax, ymax = box
        
        if boundary_type == 'vertical':
            # Box is cut by vertical line at boundary_position
            box_center_x = (xmin + xmax) / 2
            
            if box_center_x < boundary_position:
                # Box is mostly on the left side
                # Ensure it doesn't extend past boundary
                if xmax > boundary_position:
                    # Shrink to boundary
                    new_xmax = boundary_position
                    width = new_xmax - xmin
                    
                    # If resulting width is too small, extend left
                    if width < self.min_box_size:
                        new_xmin = max(0, boundary_position - self.min_box_size)
                        new_xmax = boundary_position
                        return [new_xmin, ymin, new_xmax, ymax]
                    
                    return [xmin, ymin, new_xmax, ymax]
            else:
                # Box is mostly on the right side
                # This will be handled when processing the right image
                # Return None to discard from left side
                return None
        
        else:  # horizontal
            # Box is cut by horizontal line at boundary_position
            box_center_y = (ymin + ymax) / 2
            
            if box_center_y < boundary_position:
                # Box is mostly on the top side
                if ymax > boundary_position:
                    new_ymax = boundary_position
                    height = new_ymax - ymin
                    
                    if height < self.min_box_size:
                        new_ymin = max(0, boundary_position - self.min_box_size)
                        new_ymax = boundary_position
                        return [xmin, new_ymin, xmax, new_ymax]
                    
                    return [xmin, ymin, xmax, new_ymax]
            else:
                # Box is mostly on the bottom side
                return None
        
        return box
    
    def _stitch_horizontal(self, img1, img2, boxes1, boxes2, labels1, labels2):
        """
        Stitch two images horizontally with smart boundary handling
        
        Returns:
            stitched_image: Combined image
            combined_boxes: All bounding boxes (adjusted for boundaries)
            combined_labels: All labels
        """
        # Create canvas
        stitched_height = self.target_size
        stitched_width = self.target_size * 2
        stitched_image = np.zeros((stitched_height, stitched_width, 3), dtype=np.uint8)
        
        # Place images
        stitched_image[:, :self.target_size] = img1
        stitched_image[:, self.target_size:] = img2
        
        # Process left image boxes
        combined_boxes = []
        combined_labels = []
        
        boundary_position = self.target_size
        
        for box, label in zip(boxes1, labels1):
            # Check if box is at boundary
            if self._is_box_at_boundary(box, boundary_position, 'vertical'):
                # Adjust box
                adjusted_box = self._adjust_boundary_box(box, boundary_position, 'vertical')
                if adjusted_box is not None:
                    # Verify minimum size
                    w = adjusted_box[2] - adjusted_box[0]
                    h = adjusted_box[3] - adjusted_box[1]
                    if w >= self.min_box_size and h >= self.min_box_size:
                        combined_boxes.append(adjusted_box)
                        combined_labels.append(label)
            else:
                # Box not at boundary, keep as is
                combined_boxes.append(box)
                combined_labels.append(label)
        
        # Process right image boxes (with offset)
        for box, label in zip(boxes2, labels2):
            xmin, ymin, xmax, ymax = box
            
            # Check if box is at left edge (boundary)
            if xmin < 50:  # Near left edge of right image
                # This box is at the stitch line
                # Adjust to not extend past boundary on right side
                new_xmin = max(0, xmin)
                w = xmax - new_xmin
                
                if w < self.min_box_size:
                    new_xmax = new_xmin + self.min_box_size
                    new_xmax = min(new_xmax, self.target_size)
                else:
                    new_xmax = xmax
                
                # Add offset and check size
                shifted_box = [
                    new_xmin + self.target_size,
                    ymin,
                    new_xmax + self.target_size,
                    ymax
                ]
                
                w = shifted_box[2] - shifted_box[0]
                h = shifted_box[3] - shifted_box[1]
                if w >= self.min_box_size and h >= self.min_box_size:
                    combined_boxes.append(shifted_box)
                    combined_labels.append(label)
            else:
                # Normal box, just shift
                shifted_box = [xmin + self.target_size, ymin, 
                              xmax + self.target_size, ymax]
                combined_boxes.append(shifted_box)
                combined_labels.append(label)
        
        return stitched_image, combined_boxes, combined_labels
    
    def _stitch_vertical(self, img1, img2, boxes1, boxes2, labels1, labels2):
        """
        Stitch two images vertically with smart boundary handling
        
        Returns:
            stitched_image: Combined image
            combined_boxes: All bounding boxes (adjusted for boundaries)
            combined_labels: All labels
        """
        # Create canvas
        stitched_height = self.target_size * 2
        stitched_width = self.target_size
        stitched_image = np.zeros((stitched_height, stitched_width, 3), dtype=np.uint8)
        
        # Place images
        stitched_image[:self.target_size, :] = img1
        stitched_image[self.target_size:, :] = img2
        
        # Process top image boxes
        combined_boxes = []
        combined_labels = []
        
        boundary_position = self.target_size
        
        for box, label in zip(boxes1, labels1):
            # Check if box is at boundary
            if self._is_box_at_boundary(box, boundary_position, 'horizontal'):
                # Adjust box
                adjusted_box = self._adjust_boundary_box(box, boundary_position, 'horizontal')
                if adjusted_box is not None:
                    # Verify minimum size
                    w = adjusted_box[2] - adjusted_box[0]
                    h = adjusted_box[3] - adjusted_box[1]
                    if w >= self.min_box_size and h >= self.min_box_size:
                        combined_boxes.append(adjusted_box)
                        combined_labels.append(label)
            else:
                # Box not at boundary, keep as is
                combined_boxes.append(box)
                combined_labels.append(label)
        
        # Process bottom image boxes (with offset)
        for box, label in zip(boxes2, labels2):
            xmin, ymin, xmax, ymax = box
            
            # Check if box is at top edge (boundary)
            if ymin < 50:  # Near top edge of bottom image
                # This box is at the stitch line
                new_ymin = max(0, ymin)
                h = ymax - new_ymin
                
                if h < self.min_box_size:
                    new_ymax = new_ymin + self.min_box_size
                    new_ymax = min(new_ymax, self.target_size)
                else:
                    new_ymax = ymax
                
                # Add offset and check size
                shifted_box = [
                    xmin,
                    new_ymin + self.target_size,
                    xmax,
                    new_ymax + self.target_size
                ]
                
                w = shifted_box[2] - shifted_box[0]
                h = shifted_box[3] - shifted_box[1]
                if w >= self.min_box_size and h >= self.min_box_size:
                    combined_boxes.append(shifted_box)
                    combined_labels.append(label)
            else:
                # Normal box, just shift
                shifted_box = [xmin, ymin + self.target_size, 
                              xmax, ymax + self.target_size]
                combined_boxes.append(shifted_box)
                combined_labels.append(label)
        
        return stitched_image, combined_boxes, combined_labels
    
    def _create_xml_annotation(self, filename, width, height, depth, boxes, labels):
        """
        Create XML annotation in your exact format (with <n> tags)
        
        Args:
            filename: Image filename
            width: Image width
            height: Image height
            depth: Image depth
            boxes: List of bounding boxes
            labels: List of labels
        
        Returns:
            xml_string: Formatted XML string
        """
        # Create root
        annotation = ET.Element('annotation')
        
        # Folder
        folder = ET.SubElement(annotation, 'folder')
        folder.text = 'mixed'
        
        # Filename
        filename_elem = ET.SubElement(annotation, 'filename')
        filename_elem.text = filename
        
        # Path
        path_elem = ET.SubElement(annotation, 'path')
        path_elem.text = os.path.join(self.mixed_images_dir, filename)
        
        # Source
        source = ET.SubElement(annotation, 'source')
        database = ET.SubElement(source, 'database')
        database.text = 'Unknown'
        
        # Size
        size = ET.SubElement(annotation, 'size')
        width_elem = ET.SubElement(size, 'width')
        width_elem.text = str(width)
        height_elem = ET.SubElement(size, 'height')
        height_elem.text = str(height)
        depth_elem = ET.SubElement(size, 'depth')
        depth_elem.text = str(depth)
        
        # Segmented
        segmented = ET.SubElement(annotation, 'segmented')
        segmented.text = '0'
        
        # Objects
        for box, label in zip(boxes, labels):
            obj = ET.SubElement(annotation, 'object')
            
            # Use <n> tag like your format (not <name>)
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
        
        # Convert to pretty string
        rough_string = ET.tostring(annotation, encoding='utf-8')
        reparsed = minidom.parseString(rough_string)
        pretty_xml = reparsed.toprettyxml(indent="\t")
        
        # Remove XML declaration line and extra newlines
        lines = pretty_xml.split('\n')[1:]  # Skip XML declaration
        pretty_xml = '\n'.join([line for line in lines if line.strip()])
        
        return pretty_xml
    
    def stitch_pair(self, sample1, sample2, stitch_mode='horizontal', output_index=0):
        """
        Stitch two images and create annotation
        
        Args:
            sample1: First sample dict
            sample2: Second sample dict
            stitch_mode: 'horizontal' or 'vertical'
            output_index: Output file index
        
        Returns:
            dict: Info about created mixed sample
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
        
        # Resize and adjust boxes
        img1_resized, boxes1 = self._resize_image_and_boxes(
            img1,
            [obj['bbox'] for obj in ann1['objects']],
            ann1['width'],
            ann1['height']
        )
        labels1 = [obj['name'] for obj in ann1['objects']]
        
        img2_resized, boxes2 = self._resize_image_and_boxes(
            img2,
            [obj['bbox'] for obj in ann2['objects']],
            ann2['width'],
            ann2['height']
        )
        labels2 = [obj['name'] for obj in ann2['objects']]
        
        # Stitch
        if stitch_mode == 'horizontal':
            stitched_img, combined_boxes, combined_labels = self._stitch_horizontal(
                img1_resized, img2_resized, boxes1, boxes2, labels1, labels2
            )
            final_width = self.target_size * 2
            final_height = self.target_size
        else:  # vertical
            stitched_img, combined_boxes, combined_labels = self._stitch_vertical(
                img1_resized, img2_resized, boxes1, boxes2, labels1, labels2
            )
            final_width = self.target_size
            final_height = self.target_size * 2
        
        # Create filenames
        output_filename = f'mixed_{output_index:05d}.jpg'
        output_xml_filename = f'mixed_{output_index:05d}.xml'
        
        # Save image
        output_image_path = os.path.join(self.mixed_images_dir, output_filename)
        stitched_img_bgr = cv2.cvtColor(stitched_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_image_path, stitched_img_bgr, 
                   [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Create and save XML
        xml_content = self._create_xml_annotation(
            output_filename,
            final_width,
            final_height,
            3,
            combined_boxes,
            combined_labels
        )
        
        output_xml_path = os.path.join(self.mixed_annotations_dir, output_xml_filename)
        with open(output_xml_path, 'w', encoding='utf-8') as f:
            f.write(xml_content)
        
        return {
            'output_image': output_image_path,
            'output_xml': output_xml_path,
            'source1': sample1['image_name'],
            'source2': sample2['image_name'],
            'mode': stitch_mode,
            'num_objects': len(combined_boxes),
            'classes': list(set(combined_labels))
        }
    
    def generate_mixed_dataset(self, num_samples=300, stitch_modes=['horizontal', 'vertical'],
                               random_seed=42):
        """
        Generate exactly 300 mixed images from your 650 source images
        
        Args:
            num_samples: Number of mixed images to create (default: 300)
            stitch_modes: Stitching modes to use
            random_seed: Random seed for reproducibility
        
        Returns:
            list: Info about all created samples
        """
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        print(f"\n{'='*70}")
        print(f"  Generating {num_samples} Mixed PCB Images")
        print(f"{'='*70}")
        print(f"Source samples: {len(self.samples)}")
        print(f"Target size per image: {self.target_size}x{self.target_size}")
        print(f"Minimum box size at boundaries: {self.min_box_size}px")
        print(f"Stitch modes: {stitch_modes}")
        print(f"Output directory (images): {self.mixed_images_dir}")
        print(f"Output directory (annotations): {self.mixed_annotations_dir}\n")
        
        mixed_samples = []
        failed_count = 0
        
        # Generate mixed samples
        for i in tqdm(range(num_samples), desc="Creating mixed images"):
            # Randomly select two different samples
            sample1, sample2 = random.sample(self.samples, 2)
            
            # Randomly select stitch mode
            stitch_mode = random.choice(stitch_modes)
            
            try:
                # Stitch the pair
                result = self.stitch_pair(sample1, sample2, stitch_mode, output_index=i)
                mixed_samples.append(result)
                
            except Exception as e:
                print(f"\n⚠️  Error stitching sample {i}: {e}")
                failed_count += 1
                continue
        
        # Print summary
        print(f"\n{'='*70}")
        print(f"  Generation Complete!")
        print(f"{'='*70}")
        print(f"✓ Successfully created: {len(mixed_samples)} mixed images")
        print(f"✗ Failed: {failed_count}")
        print(f"✓ Images saved to: {self.mixed_images_dir}")
        print(f"✓ Annotations saved to: {self.mixed_annotations_dir}")
        
        # Statistics
        self._print_statistics(mixed_samples)
        
        return mixed_samples
    
    def _print_statistics(self, mixed_samples):
        """Print statistics about generated dataset"""
        if not mixed_samples:
            return
        
        # Count modes
        mode_counts = {}
        for sample in mixed_samples:
            mode = sample['mode']
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
        
        # Count classes
        class_counts = {}
        images_with_class = {}
        total_objects = 0
        
        for sample in mixed_samples:
            total_objects += sample['num_objects']
            for cls in sample['classes']:
                class_counts[cls] = class_counts.get(cls, 0) + 1
                images_with_class[cls] = images_with_class.get(cls, 0) + 1
        
        print(f"\n📊 Mixed Dataset Statistics:")
        print(f"   Total mixed images: {len(mixed_samples)}")
        print(f"   Total objects: {total_objects}")
        print(f"   Avg objects per image: {total_objects / len(mixed_samples):.2f}")
        
        print(f"\n   Stitch modes:")
        for mode, count in mode_counts.items():
            print(f"   - {mode}: {count} ({100*count/len(mixed_samples):.1f}%)")
        
        print(f"\n   Classes in mixed images:")
        for cls in sorted(self.defect_classes):
            img_count = images_with_class.get(cls, 0)
            print(f"   - {cls}: {img_count} images ({100*img_count/len(mixed_samples):.1f}%)")
        print()


def visualize_stitched_sample(image_path, xml_path, output_path='visualization.jpg'):
    """
    Visualize a stitched image with bounding boxes
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    # Read image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Parse XML
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Create figure
    fig, ax = plt.subplots(1, figsize=(16, 8))
    ax.imshow(img)
    
    # Colors for each class
    colors = {
        'missing_hole': '#FF0000',     # Red
        'mouse_bite': '#00FF00',       # Green
        'open_circuit': '#0000FF',     # Blue
        'short': '#FFFF00',            # Yellow
        'spur': '#FF00FF',             # Magenta
        'spurious_copper': '#00FFFF'   # Cyan
    }
    
    # Draw bounding boxes
    for obj in root.findall('object'):
        # Get name (handle both <n> and <name> tags)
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
        
        # Draw rectangle
        rect = patches.Rectangle(
            (xmin, ymin), width, height,
            linewidth=2,
            edgecolor=colors.get(name, 'white'),
            facecolor='none'
        )
        ax.add_patch(rect)
        
        # Add label
        ax.text(
            xmin, ymin - 5,
            f'{name} ({width}x{height})',
            color='white',
            fontsize=9,
            bbox=dict(facecolor=colors.get(name, 'black'), alpha=0.7, pad=2)
        )
    
    # Draw stitch line indicator
    img_height, img_width = img.shape[:2]
    if img_width == 4000:  # Horizontal stitch
        ax.axvline(x=2000, color='red', linestyle='--', linewidth=2, alpha=0.5, 
                   label='Stitch Line')
    elif img_height == 4000:  # Vertical stitch
        ax.axhline(y=2000, color='red', linestyle='--', linewidth=2, alpha=0.5,
                   label='Stitch Line')
    
    ax.legend(loc='upper right')
    ax.axis('off')
    ax.set_title('Mixed PCB Image with Defect Annotations', fontsize=14, pad=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved to: {output_path}")
    plt.close()


# ==============================================================================
# MAIN SCRIPT - Run this to create 300 mixed images
# ==============================================================================

if __name__ == "__main__":
    """
    Main execution script
    Creates 300 mixed images from your 650 source images
    """
    
    print("\n" + "="*70)
    print("  PCB DEFECT DETECTION - MIXED IMAGE GENERATOR")
    print("="*70)
    print("  Creating 300 mixed training images from 650 source images")
    print("  Handling boundary boxes with 15px minimum size")
    print("="*70 + "\n")
    
    # ========================================
    # CONFIGURATION
    # ========================================
    
    ROOT_DIR = '/Users/nakulpatel/Desktop/CNN + Transformer/PCB_DATASET'  # Updated to point to actual dataset
    TARGET_SIZE = 1800                           # Resize each image to 2000x2000
    NUM_MIXED = 300                               # Create exactly 300 mixed images
    MIN_BOX_SIZE = 15                             # Minimum 15px for boundary boxes
    RANDOM_SEED = 42
    
    # ========================================
    # CREATE STITCHER
    # ========================================
    
    stitcher = PCBImageStitcherAdvanced(
        root_dir=ROOT_DIR,
        target_size=TARGET_SIZE,
        min_box_size=MIN_BOX_SIZE
    )
    
    # ========================================
    # GENERATE 300 MIXED IMAGES
    # ========================================
    
    mixed_samples = stitcher.generate_mixed_dataset(
        num_samples=NUM_MIXED,
        stitch_modes=['horizontal', 'vertical'],
        random_seed=RANDOM_SEED
    )
    
    # ========================================
    # VISUALIZE SAMPLES
    # ========================================
    
    print("\n📸 Creating sample visualizations...")
    
    # Visualize first 10 mixed images
    num_to_visualize = min(10, len(mixed_samples))
    for i in range(num_to_visualize):
        sample = mixed_samples[i]
        visualize_stitched_sample(
            sample['output_image'],
            sample['output_xml'],
            output_path=f'mixed_viz_{i:03d}.jpg'
        )
    
    print(f"\n{'='*70}")
    print("  ✅ COMPLETE!")
    print(f"{'='*70}")
    print(f"  Created: {len(mixed_samples)} mixed images")
    print(f"  Location: {stitcher.mixed_images_dir}")
    print(f"  Annotations: {stitcher.mixed_annotations_dir}")
    print(f"  Visualizations: mixed_viz_*.jpg")
    print(f"{'='*70}\n")
