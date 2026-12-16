"""Train a hybrid member with complementary multi-scale mixing."""
from aug_r10 import MultiScaleAugment
from hybrid_r7 import HybridResNet
from fit_r2 import main


if __name__ == '__main__':
    main(network_cls=HybridResNet, augment_cls=MultiScaleAugment,
         augmentation_description='CutMix p=0.25, ResizeMix p=0.25 (bilinear full donor, side 8..25, exact area labels), cutout 16 p=0.5. Scale probabilities by strength 1 until 85% then linear to 0.25.')
