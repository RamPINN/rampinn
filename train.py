import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from networks import RamPINN
from pi_losses import composite_loss
from dataset import SpectraDataset, get_dataset

# Old model code...
# model = DualOutputFNO(modes, width).to(device)
# model = DualOutputResNet1D(input_dim, num_channels, num_blocks).to(device)
# num_channels = 64
# num_blocks = 4


def main():
    torch.cuda.empty_cache()
    torch.manual_seed(42)
    generator = torch.Generator().manual_seed(42)

    data_folder = "data_synthetic/"
    dataset: SpectraDataset = get_dataset(data_folder, scale_type="minmax", degree=None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create DataLoaders for batching
    BATCH_SIZE = 1

    WAVE_LENGTH = 1000  # spectral length (e.g., 2000 channels)
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 1000

    # Split into train and test sets (e.g., 80% train, 20% test)
    for train_ratio in [0.8, 0.75, 0.5, 0.25]:
        print(f"\n--- Testing Train Ratio: {train_ratio} ---")
        for run in range(5):  # this not proper cross-validation, just different splits...
            print(f"  Run {run + 1}/5")
            train_dataset, test_dataset = random_split(dataset, [train_ratio, 1.0 - train_ratio], generator=generator)

            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)  # shuffle=True, generator=generator needed?
            test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

            model = RamPINN(WAVE_LENGTH).to(device)
            optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
            # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min")
            lambdas = {"mse": 10.0, "kk": 1.0, "nrb": 10.0}

            #    Training loop
            model.train()
            time_start = time.time()
            for epoch in range(NUM_EPOCHS):
                epoch_loss = 0.0
                epoch_components = {"mse": 0.0, "kk": 0.0, "nrb": 0.0}
                for x_cars, y_raman in train_loader:
                    # Move data to device
                    x_cars = x_cars.to(device)  # shape: (batch, s)
                    y_raman = y_raman.to(device)  # shape: (batch, s)

                    optimizer.zero_grad()
                    y_res, y_nrb = model(x_cars)
                    # The return type of composite_loss is handled based on the extra argument
                    res = composite_loss(y_raman, y_res, y_nrb, x_cars, lambdas, return_components=True)
                    loss, components = res  # type: ignore
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                    for k, v in components.items():  # type: ignore
                        epoch_components[k] += v

                if epoch % 100 == 0:
                    time_end = time.time()
                    avg_loss = epoch_loss / len(train_loader)
                    comp_str = ", ".join([f"{k}: {v / len(train_loader):.6f}" for k, v in epoch_components.items()])
                    print(f"Epoch {epoch + 1}/{NUM_EPOCHS}, Loss: {avg_loss:.6f} ({comp_str})")
                    print(f"Time for last 100 epochs: {time_end - time_start:.2f} seconds")
                    time_start = time.time()

            # test the model
            model.eval()
            test_loss = 0.0
            test_components = {"mse": 0.0, "kk": 0.0, "nrb": 0.0}
            with torch.no_grad():
                for x_cars, y_raman in test_loader:
                    x_cars = x_cars.to(device)
                    y_raman = y_raman.to(device)

                    y_res, y_nrb = model(x_cars)
                    loss, components = composite_loss(y_raman, y_res, y_nrb, x_cars, lambdas, return_components=True)  # type: ignore
                    test_loss += loss.item()
                    for k, v in components.items():  # type: ignore
                        test_components[k] += v

            avg_test_loss = test_loss / len(test_loader)
            test_comp_str = ", ".join([f"{k}: {v / len(test_loader):.6f}" for k, v in test_components.items()])
            print(f"Test Loss: {avg_test_loss:.6f} ({test_comp_str})")

            # save the model
            # torch.save(
            #     model.state_dict(),
            #     f"saved_models/abl/model_mpaa_composite_loss_supervised_{train_ratio * 100}_{run}.pth",
            # )

            # Save the model
            # torch.save(
            #    model.state_dict(),
            #    f"saved_models/abl/model_mpaa_composite_loss_supervised_{train_ratio*100}_{run}.pth",
            # )
            # Save the model
            # test_dataset = dataset.cars
            # prediction = model(test_input)
            # prediction_numpy = prediction.cpu().detach().numpy()
            # Save the prediction
            # np.save("saved_models/prediction.npy", prediction_numpy)
            # test_input_numpy = test_input.cpu().detach().numpy()
            # Save the test input
            # np.save("saved_models/test_input_cars.npy", test_input_numpy)
            # Save the test output
            # test_output = test_output.cpu().detach().numpy()
            # Save the test output
            # np.save("saved_models/test_ground_truth_raman.npy", test_output)


if __name__ == "__main__":
    main()
