from src.clustering.run import save_deployed_model


def main():
    path = save_deployed_model()
    print("Saved", path)


if __name__ == "__main__":
    main()