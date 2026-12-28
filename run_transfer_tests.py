"""Transfer one policy across architectures or datasets at 28 by 28 pixels."""
from run_transfer import DATASETS, MODELS, parser, run


def main():
    cli = parser()
    cli.description = __doc__
    cli.add_argument('target_dataset', choices=DATASETS)
    cli.add_argument('target_model', choices=MODELS)
    args = cli.parse_args()
    if (args.dataset, args.model) == (args.target_dataset, args.target_model):
        cli.error('Change the dataset or the model for transfer')
    seeds = (1, 2, 3) if args.dataset == args.target_dataset else (1,)
    run(args, args.target_dataset, args.target_model, 28, seeds)


if __name__ == '__main__':
    main()
