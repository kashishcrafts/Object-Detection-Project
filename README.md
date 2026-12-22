# Object Detection Project

A computer vision notebook that fine-tunes a MobileNetV2 detector with TensorFlow and OpenCV and draws bounding boxes with labels and confidence scores on test images.

## What it does

- Loads a small set of images from FiftyOne's Open Images v7 dataset, keeping the classes Person, Laptop, and Chair.
- Builds a detector on a frozen MobileNetV2 backbone with two output heads: one for bounding box coordinates and one for class labels.
- Trains the heads with a masked box loss for the box output and sparse categorical cross entropy for the label output, using early stopping and a learning rate reducer.
- Runs the trained model on test images and writes annotated results with OpenCV.

## Project layout

```text
Kashish Shaikh_Object Detection/
  notebook/Object_Detection_Project.ipynb   training and inference notebook
  data/                                     test images
  outputs/                                  annotated detection results
  report/                                   project report PDFs
  misc/                                     requirements.txt
```

## How to run

The notebook was written for Google Colab with a GPU runtime. It uses the FiftyOne Open Images v7 zoo dataset, which downloads on first run.

```bash
pip install -r "Kashish Shaikh_Object Detection/misc/requirements.txt"
jupyter notebook "Kashish Shaikh_Object Detection/notebook/Object_Detection_Project.ipynb"
```

Run the cells from top to bottom. Annotated outputs land in the outputs folder.

## Sample outputs

![Detection result 1](Kashish%20Shaikh_Object%20Detection/outputs/result-1.png)

![Detection result 2](Kashish%20Shaikh_Object%20Detection/outputs/result-2.png)

![Detection result 3](Kashish%20Shaikh_Object%20Detection/outputs/result-3.png)

## Limitations

- The notebook is a learning project and was run on a small subset of Open Images.
- It needs a GPU runtime and a dataset download, so results are not reproduced in CI.
- The report folder has no recorded metrics table yet; I am adding one before calling this evaluated.

## Report and original notes

- [Project report PDF](Kashish%20Shaikh_Object%20Detection/report/Object_Detection_Project.pdf)
- [Original folder notes](Kashish%20Shaikh_Object%20Detection/README.md)

## Author

Kashish Kalim Shaikh, Computer Engineering student.
