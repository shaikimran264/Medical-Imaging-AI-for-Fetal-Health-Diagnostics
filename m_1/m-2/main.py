from utils import *
from model_ff_1 import AttentionUNet
from torchvision.utils import make_grid
from train import train_and_test
from loss import dice_coeff, FocalLoss
import torch
import torch.nn as nn
import pickle
import os 

data_dir = os.path.expanduser('~/all_important_files/pp')
batch_size = 8
epochs = 100
dataloaders = get_data_loaders(data_dir, batch_size=batch_size)


def train():
    model = AttentionUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    criterion = FocalLoss()

    trained_model, train_epoch_losses, test_epoch_losses = train_and_test(model, dataloaders, optimizer, criterion, num_epochs=epochs)

    return trained_model, train_epoch_losses, test_epoch_losses


def plot_prediction(model, dataloaders,save_path=None):

    dataiter = iter(dataloaders['test'])
    #batch = dataiter.next()
    batch = next(dataiter)

    f = plt.figure(figsize=(20, 20))
    grid_img = make_grid(batch['mask'])
    grid_img = grid_img.permute(1, 2, 0)
    plt.imshow(grid_img)
    plt.title('Ground truth')
    plt.show()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    inputs = batch['image'].to(device)
    prediction = model(inputs).detach().cpu()

    f = plt.figure(figsize=(20, 20))
    grid_img = make_grid(prediction)
    grid_img = grid_img.permute(1, 2, 0)
    plt.imshow(grid_img)
    plt.title('Prediction')

    if save_path:
        plt.savefig(os.path.join(save_path, 'prediction.png'))

    plt.show()


'''trained_model = train()
plot_prediction(trained_model, dataloaders)'''
model_dir=os.path.expanduser('~/all_important_files/pp/medical_imaging_2/Finals_2')
train_loss_path = os.path.join(model_dir, 'train_epoch_losses.pkl')
test_loss_path = os.path.join(model_dir, 'test_epoch_losses.pkl')

trained_model, train_epoch_losses, test_epoch_losses = train()
print("training completed")

model_path = os.path.join(model_dir, 'attention_unet.pth')
torch.save(trained_model.state_dict(), model_path)
print(f"Model saved at {model_path}")

with open(train_loss_path, 'wb') as f:
    pickle.dump(train_epoch_losses, f)

with open(test_loss_path, 'wb') as f:
    pickle.dump(test_epoch_losses, f)

print("Training losses saved.")

plot_prediction(trained_model, dataloaders,save_path=model_dir)
plot_batch_from_dataloader(dataloaders, 4,save_path=model_dir)

'''image = cv2.imread('data/training/images/21_training.tif')
image = cv2.copyMakeBorder(image, top=4, bottom=4, left=6, right=5,
                           borderType=cv2.BORDER_CONSTANT)

img_yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
clahe = cv2.createCLAHE(clipLimit=2.0)
img_yuv[:, :, 0] = clahe.apply(img_yuv[:, :, 0])
img_output = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
plt.imshow(img_output)
plt.show()'''
