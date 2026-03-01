# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024

### Added
- Initial release of DETR PCB Defect Detection
- Modular project structure with separate dataset, model, and utility modules
- Complete training pipeline with CLI arguments
- Inference script for single images and batch processing
- Resume training from checkpoints functionality
- Early stopping with configurable patience
- Learning rate scheduling with cosine annealing
- Comprehensive data augmentation pipeline
- Configuration management system
- Professional documentation (README, QUICKSTART, CONTRIBUTING)
- Example usage scripts and code snippets
- GitHub Actions CI/CD workflow
- MIT License

### Advanced Features
- **Focal Loss fine-tuning** for improved performance on hard examples
  - Custom FocalLoss implementation
  - Two-stage training strategy
  - Configurable alpha and gamma parameters
- **PCB Image Stitching** data augmentation
  - Half-stitching strategy (recommended)
  - Full-image stitching strategy
  - Automatic annotation merging
  - Maintains Pascal VOC format
- **Experimental results documentation**
  - Training curves for all strategies
  - Per-class performance analysis
  - Visual examples of augmentation strategies
- **Kaggle dataset integration**
  - Pre-augmented dataset available
  - Ready-to-use splits
  - Improved training efficiency

### Performance
- Baseline: 81.9% mAP@0.5
- With data augmentation: 84.9% mAP@0.5 (+3.0%)
- With focal loss fine-tuning: Further improvements on rare classes
- Per-class AP ranging from 76.9% to 97.0%

### Documentation
- Comprehensive README with detailed setup instructions
- Quick start guide for immediate use
- Detailed experiment documentation with results
- Training pipeline visualization and guide
- Data augmentation strategy comparison
- Stitchers documentation with usage examples
- Project overview with architecture details
- GitHub deployment checklist
- Contributing guidelines
- Code examples and notebooks

## [Unreleased]

### Planned Features
- [ ] Additional data augmentation techniques
- [ ] Support for other object detection architectures
- [ ] Automatic hyperparameter tuning
- [ ] Model quantization for edge deployment
- [ ] Real-time inference optimization
- [ ] Web-based demo interface
- [ ] TensorBoard integration
- [ ] Distributed training support
- [ ] Model ensembling
- [ ] Active learning pipeline

### Potential Improvements
- [ ] Vertical stitching support
- [ ] Custom split ratios for stitching
- [ ] Multi-image grid stitching
- [ ] Additional loss functions
- [ ] Class-balanced sampling
- [ ] Mixup augmentation
- [ ] AutoAugment policy search
- [ ] Knowledge distillation
- [ ] Semi-supervised learning

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for information on how to contribute to this changelog and the project.
