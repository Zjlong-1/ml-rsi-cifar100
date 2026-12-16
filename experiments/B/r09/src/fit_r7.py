"""Train the hybrid spatial-attention backbone with the R2 SAM and EMA recipe."""
from fit_r2 import main
from hybrid_r7 import HybridResNet

if __name__ == '__main__':
    main(network_cls=HybridResNet)
