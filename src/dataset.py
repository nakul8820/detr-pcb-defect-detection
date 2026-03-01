import os
import xml.etree.ElementTree as ET

import cv2
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split


class PCBDetectionDataset(Dataset):
    """Dataset for PCB Defect Detection"""
    
    DEFECT_CLASSES = [
        'missing_hole',
        'mouse_bite',
        'open_circuit',
        'short',
        'spur',
        'spurious_copper',
    ]

    def __init__(self, root_dir, processor='c', transform=None):
        self.root_dir = root_dir
        self.processor = processor
        self.transform = transform

        self.class_to_idx = {name: i for i, name in enumerate(self.DEFECT_CLASSES)}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.num_classes = len(self.DEFECT_CLASSES)

        img_base = os.path.join(root_dir, 'images')
        ann_base = os.path.join(root_dir, 'Annotations')

        self.samples = []
        for root, _, files in os.walk(ann_base):
            for f in sorted(files):
                if not f.endswith('.xml'):
                    continue
                xml_path = os.path.join(root, f)
                rel_path = os.path.relpath(xml_path, ann_base)
                img_path = os.path.join(img_base, rel_path).replace('.xml', '.jpg')
                if os.path.exists(img_path):
                    self.samples.append((img_path, xml_path))

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in {root_dir}")
        '''
        print(f"✅ Loaded: {len(self.samples)} samples")
        print(f"   Classes (1-indexed): {self.class_to_idx}\n")
        '''
        self._print_distribution()

    def _parse_xml(self, xml_path):
        """Parse XML annotation file"""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        size = root.find('size')
        img_w = float(size.find('width').text)
        img_h = float(size.find('height').text)

        boxes, labels = [], []
        for obj in root.findall('object'):
            name = obj.find('name').text.lower().strip()
            if name not in self.class_to_idx:
                continue
            bbox = obj.find('bndbox')
            xmin = max(0.0, min(float(bbox.find('xmin').text), img_w))
            ymin = max(0.0, min(float(bbox.find('ymin').text), img_h))
            xmax = max(0.0, min(float(bbox.find('xmax').text), img_w))
            ymax = max(0.0, min(float(bbox.find('ymax').text), img_h))
            if xmax <= xmin or ymax <= ymin:
                continue
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.class_to_idx[name])

        return boxes, labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, xml_path = self.samples[idx]

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes, labels = self._parse_xml(xml_path)

        if self.transform:
            aug = self.transform(image=image, bboxes=boxes, labels=labels)
            image = aug['image']
            boxes = list(aug['bboxes'])
            labels = list(aug['labels'])

        annotations = []
        for box, label in zip(boxes, labels):
            x, y, x2, y2 = box
            w = x2 - x
            h = y2 - y
            annotations.append({
                "bbox": [x, y, w, h],
                "category_id": label,
                "area": w * h,
                "iscrowd": 0,
            })

        target = {"image_id": idx, "annotations": annotations}
        encoding = self.processor(images=image, annotations=target, return_tensors="pt")

        pixel_values = encoding["pixel_values"].squeeze(0)
        pixel_mask = encoding["pixel_mask"].squeeze(0)
        proc_labels = encoding["labels"][0]

        return pixel_values, pixel_mask, proc_labels

    def get_splits(self, train_ratio=0.70, val_ratio=0.20, test_ratio=0.10, random_state=42):
        """Split dataset into train/val/test"""
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
        indices = list(range(len(self.samples)))
        train_idx, temp_idx = train_test_split(
            indices, test_size=(1 - train_ratio), random_state=random_state, shuffle=True
        )
        val_size = val_ratio / (val_ratio + test_ratio)
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=(1 - val_size), random_state=random_state, shuffle=True
        )
        print(f"Split → Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")
        return train_idx, val_idx, test_idx

    def _print_distribution(self):
        """Print class distribution statistics"""
        class_counts = {name: 0 for name in self.DEFECT_CLASSES}
        images_with_defects = 0
        total_instances = 0

        for _, xml_path in self.samples:
            _, labels = self._parse_xml(xml_path)
            if labels:
                images_with_defects += 1
            for label in labels:
                class_name = self.idx_to_class[label]
                class_counts[class_name] += 1
                total_instances += 1

        print("Dataset Statistics:")
        print(f"  Total images: {len(self.samples)}")
        print(f"  Images with defects: {images_with_defects}")
        print(f"  Total defect instances: {total_instances}")
        print("\nClass Distribution:")
        for name, count in class_counts.items():
            pct = 100 * count / total_instances if total_instances > 0 else 0
            print(f"  {name:<20} {count:4d} ({pct:5.1f}%)")

if __name__ == "__main__":
    # 1. Initialize your dataset
    # Replace with your actual class name and required paths
    dataset = PCBDetectionDataset(root_dir="/Users/nakulpatel/Desktop/DETR/detr-pcb-defect-detection/data/PCB_DATASET", processor='c')
    
    print(f"Total samples: {len(dataset)}")
    '''
    # 2. Grab one sample
    image, root_dir = dataset[0]

    # 3. Quick sanity checks
    print(f"Image shape: {image.shape}") # Should be [3, H, W]
    print(f"Labels found: {target['labels']}")
    print(f"Bboxes found: {target['boxes']}")
    
    # Optional: If you want to see the image (requires matplotlib)
    # import matplotlib.pyplot as plt
    # plt.imshow(image.permute(1, 2, 0))
    # plt.show()
    '''