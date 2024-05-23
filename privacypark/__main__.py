import hydra
import ray

from . import run_workflow


@hydra.main(version_base=None, config_path="conf", config_name="workflow")
def main(cfg):
    ray.init(ignore_reinit_error=True, num_cpus=8)
    run_workflow(cfg)


if __name__ == "__main__":
    main()
