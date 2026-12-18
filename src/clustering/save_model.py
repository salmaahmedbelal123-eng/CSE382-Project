from src.clustering.run import save_deployed_model


def main():
    path = save_deployed_model()
    print("Saved", path)


if _name_ == "_main_":
    main()