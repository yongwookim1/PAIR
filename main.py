from utils.helpers import init_args
from train.PSR_text_trainer import train_PSR_text_mode
from train.PSR_image_trainer import train_PSR_image_mode
from train.PSR_drop_trainer import train_PSR_drop_mode


def main():
    """
    Main entry point for PAIR (PSR) training modes.
    
    Available training modes:
    - PSR_text: Paired Sample Regularization with text conditioning
    - PSR_image: Paired Sample Regularization with image conditioning
    - PSR_drop: Paired Sample Regularization with conditional dropout
    """
    args = init_args()

    if args.modality == 'PSR_text':
        train_PSR_text_mode(args)
    elif args.modality == 'PSR_image':
        train_PSR_image_mode(args)
    elif args.modality == 'PSR_drop':
        train_PSR_drop_mode(args)
    else:
        raise ValueError(f"Unknown modality: {args.modality}. Available options: PSR_text, PSR_image, PSR_drop")


if __name__ == "__main__":
    main()
