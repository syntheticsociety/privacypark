from . import run_workflow
import hydra


@hydra.main(version_base=None, config_path="conf", config_name="workflow")
def main(cfg):
    run_workflow(cfg)


if __name__ == "__main__":
    main()
