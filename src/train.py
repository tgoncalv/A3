import logging
import time

from A3.core.types import ArgsDict
from A3.lib.engine.base import (
    sample_one_batch,
    test,
)
from A3.lib.framework import save_custom_model
from A3.lib.runtime import (
    choose_train_step,
    create_writer,
    load_args,
    load_context,
    log_metrics,
    prepare_run,
)

logger = logging.getLogger("__name__")


def main(args: ArgsDict) -> None:
    """The main script."""
    if args.pretrain_cls:
        args.max_epoch = args.pretrain_epochs
    elif args.finetune_a3m:
        args.max_epoch = args.finetune_a3m_epochs

    writer = create_writer(args)
    run = load_context(args, writer=writer)

    # print network I/O summary as a very first forward pass
    run.model.forward_summary(run.fixed_images)

    train_step = choose_train_step(args)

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

    cur_acc_mean = run.acc_mean
    best_acc_mean = run.acc_mean
    for epoch in range(run.start_epoch + 1, args.max_epoch + 1, 1):
        start_t = time.time()
        # training
        args.current_epoch = epoch
        train_res = train_step(
            dataloader=run.required_train_loader,
            model=run.model,
            args=args,
            writer=writer,
        )
        log_metrics(
            f"Train epoch {epoch}",
            train_res,
            epoch,
            writer=writer,
            tag_prefix="Train (Epoch)",
        )

        # update learning rate
        run.model.update_learning_rate()

        # save model
        if (
            args.debug
            or epoch % args.save_interval == 0
            or epoch == args.max_epoch
        ):
            save_custom_model(
                args.output,
                model_name=run.model_name,
                epoch=epoch,
                acc_mean=best_acc_mean,
                model=run.model,
            )

        # visualize
        _viz = args.sample_interval > 0 and epoch % args.sample_interval == 0
        if args.debug or _viz:
            sample_one_batch(
                images=run.fixed_images,
                labels=run.fixed_labels,
                model=run.model,
                args=args,
                attackers=run.attackers,
            )

        # test
        if args.debug or epoch % args.test_interval == 0:
            test_res = test(
                dataloader=run.test_loader,
                model=run.model,
                args=args,
                attackers=run.attackers,
                writer=writer,
            )
            log_metrics(
                f"Test epoch {epoch}",
                test_res,
                epoch,
                writer=writer,
                tag_prefix="Test (Epoch)",
            )
            cur_acc_mean = test_res["acc_mean"]

        # save BEST model (other than scheduled saving)
        if cur_acc_mean > best_acc_mean:
            best_acc_mean = cur_acc_mean
            save_custom_model(
                args.output,
                model_name=run.model_name,
                epoch=epoch,
                acc_mean=best_acc_mean,
                suffix="best",
                model=run.model,
            )

        end_t = time.time()
        logger.info(f"epoch {epoch}, time: {end_t - start_t}s")

        if args.debug:
            break

    time.sleep(5)


if __name__ == "__main__":
    print()  # add an empty line for better readability on the terminal
    args = prepare_run(load_args(), prefix="train")
    main(args)
