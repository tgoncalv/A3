import logging
import time

from A3.core.types import ArgsDict
from A3.lib.engine.base import (
    get_stats,
    sample_gradcam,
    sample_one_batch,
    test,
)
from A3.lib.runtime import load_args, load_context, log_metrics, prepare_run

logger = logging.getLogger("__name__")


def main(args: ArgsDict) -> None:
    """The main script."""
    run = load_context(args)

    # print network I/O summary as a very first forward pass
    run.model.forward_summary(run.fixed_images)

    # plot stats
    if args.save_all_stats:
        get_stats(dataloader=run.test_loader, model=run.model, args=args)

    # visualize
    if args.sample_first:
        sample_one_batch(
            images=run.fixed_images,
            labels=run.fixed_labels,
            model=run.model,
            args=args,
            attackers=run.attackers,
            sample_first=True,
        )
    if args.sample_gradcam:
        sample_gradcam(
            images=run.fixed_images,
            labels=run.fixed_labels,
            model=run.model,
            args=args,
            attackers=run.attackers,
        )
    # test
    test_res = test(
        dataloader=run.test_loader,
        model=run.model,
        args=args,
        attackers=run.attackers,
        fast=args.fast_test,
    )
    log_metrics(
        f"Test pre-trained epoch {run.start_epoch}",
        test_res,
        run.start_epoch,
    )

    time.sleep(5)


if __name__ == "__main__":
    print()  # add an empty line for better readability on the terminal
    args = prepare_run(load_args(), prefix="test")
    main(args)
