<h2>TensorFlow-FlexUNet-Image-Segmentation-BraTS-Africa-Glioma-T2W (2026/04/06)</h2>
Sarah T. Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for <b>BraTS-Africa-Glioma-T2W</b> based on 
our <a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet</a>
 (<b>TensorFlow Flexible UNet Image Segmentation Model for Multiclass</b>), and a 512x512 pixels upscaled PNG
 <a href="https://drive.google.com/file/d/1fVXIY2UPhL-zxaOg4v1jYVpzB-KW4u0X/view?usp=sharing">
BraTS-Africa-Glioma-T2W-ImageMask-Dataset.zip</a> 
(<a href="https://creativecommons.org/licenses/by/4.0/">
CC BY 4.0
</a>), which was derived by us from <br><br>
<a href="https://www.cancerimagingarchive.net/collection/brats-africa/">
BraTS-Africa | Expanding the Brain Tumor Segmentation (BraTS) data to include African Populations
</a> on CANCER IMAGING ARCHIVE 
<br><br>
<hr>
<b>Actual Image Segmentation for BraTS-Africa-Glioma-T2W Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the 
ground truth masks.
<br><br>
<b>class_color_map = {NCR (Necrotic Tumor Core):blue, ED (Edema):green, ET (Enhancing Tumor):red}</b>
<br><br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/images/10001_121.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/masks/10001_121.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test_output/10001_121.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/images/10002_77.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/masks/10002_77.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test_output/10002_77.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/images/10005_103.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/masks/10005_103.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test_output/10005_103.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1. Dataset Citation</h3>
The dataset used here was taken from <br><br>
<a href="https://www.cancerimagingarchive.net/collection/brats-africa/">
BraTS-Africa | Expanding the Brain Tumor Segmentation (BraTS) data to include African Populations
</a> on CANCER IMAGING ARCHIVE. 
<br><br>
The following explanation was taken from the above web site.<br><br>
The dataset is a collection of retrospective pre-operative brain magnetic resonance imaging (MRI) scans, 
clinically acquired from six diagnostic centers in Nigeria. <br>
The scans are from 146 patients who have brain MRIs indicating central nervous system neoplasms, diffuse glioma, 
low-grade glioma, or glioblastoma/high-grade glioma. <br>
The brain scans were multiparametric MR images (mpMRI), 
specifically T1, T1 CE, T2, and T2 FLAIR,  acquired on 1.5T MRI between January 2010 and December 2022. 
<br><br>
Scans were obtained from different scanners using each center’s acquisition protocol. <br>
Each scan was de-identified and de-faced to remove personal identifiers and presented in 
their original state with respect to resolution and orientation. <br>
To ensure uniformity across scans and modalities, a standardized pre-processing protocol 
was applied to adjust the image dimensions and voxel sizes. <br>
The scans were extracted from the PACs as DICOM files and converted to the Neuroimaging Informatics 
Technology Initiative (NlfTI) file format to facilitate computational analysis, following the 
well-accepted pre-processing protocol of the International Brain Tumour Segmentation (BraTS) challenge. 
All scans were subjected to sanity checks to confirm the presence of all required sequences. 
Specifically, all mpMRI volumes were reoriented to the left posterior-superior (LPS) coordinate system, 
and the T1 CE scan of each patient was rigidly (6 degrees of freedom) registered and resampled to an 
isotropic resolution of 1 mm3 based on a common anatomical atlas, namely SRI. 
The remaining scans (i.e., T1, T2, FLAIR) of each patient were then rigidly co-registered to this resampled T1 CE 
scan by first obtaining the rigid transformation matrix to T1 CE, then combining with the transformation 
matrix from T1 CE to the SRI atlas, and resampling. The N4 bias field correction was applied in all scans 
to correct for intensity non-uniformities caused by the inhomogeneity of the scanner's magnetic field during 
image acquisition to facilitate an improved registration of all scans to the common anatomical atlas. <br>
Brain extraction was also performed using a standard process for  skull-stripping to remove all non-brain 
tissue (including neck, fat, eyeballs, and skull) 
from the image and create a brain mask to  enable further computational analyses. 
<br><br>
<b>Inclusion Criteria</b><br>
All Brain MRI Scans of patients with clinical features of brain tumors from the study site acquired between 
January 2010 and December 2022, including, central nervous system (CNS) neoplasms, 
specifically diffuse glioma, or low-grade glioma (LGG) or glioblastoma/high-grade glioma (GBM/HGG).
<br><br>
<b>Exclusion Criteria</b><br>
Any brain image or scan that is not an MRI or acquired before January 2010 or after December 2022.
<br><br>
<b>Image Annotation</b><br>
The expert-annotated tumor sub-regions for each of the 146 cases are provided along with a 
metadata (csv file) of study location, scanner type, where available.
<br><br>
<b>Citations & Data Usage Policy</b><br>
Data Citation Required: Users must abide by the <a href="https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/"
>TCIA Data Usage Policy and Restrictions. </a>
Attribution must include the following citation, including the Digital Object Identifier:
<br><br>
<b>Data Citation</b><br>
Adewole, M., Rudie, J.D., Gbadamosi, A., Zhang, D., Raymond, C., Ajigbotoshso, J., Toyobo, O., Aguh, <br>
K., Omidiji, O., Akinola R., Suwaid, M.A., Emegoakor, A., Ojo, N., Kalaiwo, C., Babatunde, G., Ogunleye, <br>
A., Gbadamosi, Y., Iorpagher, K., Onuwaje M., Betiku B., Saluja, R., Menze, B., Baid, U., Bakas, S., <br>
Dako, F., Fatade A., Anazodo, U.C. <br>
(2024) Expanding the Brain Tumor Segmentation (BraTS) data to include African Populations (BraTS-Africa) (version 1)
 [Dataset]. <br>
 The Cancer Imaging Archive. <a href="https://doi.org/10.7937/v8h6-8x67">https://doi.org/10.7937/v8h6-8x67</a>
<br><br>
<b>License</b><br>
<a href="https://creativecommons.org/licenses/by/4.0/">
CC BY 4.0</a>
<br>
<br>
<h3>2 BraTS-Africa-Glioma-T2W ImageMask Dataset</h3>
<h3>2.1 Download BraTS-Africa-Glioma-T2W Dataset</h3>
 If you would like to train this BraTS-Africa-Glioma-T2W Segmentation model by yourself,
 please download the dataset from the google drive our downscaled 
 <a href="https://drive.google.com/file/d/1fVXIY2UPhL-zxaOg4v1jYVpzB-KW4u0X/view?usp=sharing">
BraTS-Africa-Glioma-T2W-ImageMask-Dataset.zip</a> 
(<a href="https://creativecommons.org/licenses/by/4.0/">
CC BY 4.0
</a>)
, expand the downloaded ImageMaskDataset and put it under <b>./dataset</b> folder to be:
<br>
<pre>
./dataset
└─BraTS-Africa-Glioma-T2W
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>BraTS-Africa-Glioma-T2W Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/BraTS-Africa-Glioma-T2W_Statistics.png" width="512" height="auto"><br>
<br><br>
As shown above, the number of images of train and valid datasets is large enough to use for the
 training set of our segmentation model.
<br><br>
<h4>2.2 ImageMask Dataset Derivation</h4>
The folder structure of <b>BraTS_Africa</b> is the following.<br>
<pre>
./BraTS_Africa
 ├-51_OtherNeoplasms
...
 └-95_Glioma
    ├─BraTS-SSA-00002-000
    │  ├─BraTS-SSA-00002-000-seg.nii.gz
    │  ├─BraTS-SSA-00002-000-t1c.nii.gz
    │  ├─BraTS-SSA-00002-000-t1n.nii.gz
    │  ├─BraTS-SSA-00002-000-t2f.nii.gz
    │  └─BraTS-SSA-00002-000-t2w.nii.gz
...
    ├─BraTS-SSA-00007-000
...
    └─BraTS-SSA-00230-000
        ├─BraTS-SSA-00230-000-seg.nii.gz
        ├─BraTS-SSA-00230-000-t1c.nii.gz
        ├─BraTS-SSA-00230-000-t1n.nii.gz
        ├─BraTS-SSA-00230-000-t2f.nii.gz
        └─BraTS-SSA-00230-000-t2w.nii.gz
</pre>
We used a simple Python script and the following class-color-mapping table to generate our PNG T2W dataset with colorized masks 
from <b>*_seg.nii.gz</b> and <b>*_t2w.nii.gz</b> files under 
<b>./95_Glioma/BraTS-SSA-00002-*/</b> folders.<br>
<br>
<table border="1" style="border-collapse: collapse;">
<tr><th>Index</th><th>Category</th><th>Color </th><th>RGB triplet</th></tr>
<tr>
<td>1</td><td>NCR(Necrotic Tumor Core)</td><td>blue</td><td>(0,0,255)</td><tr>
<td>2</td><td>ED (Edema)</td><td>green</td><td>(0,255,0)</td><tr>
<td>3</td><td>ET (Enhancing Tumor)</td><td>red</td><td>(255,0,0)</td><tr>
</table>
<br>
We excluded all empty black masks and their corresponding images to generate our PNG dataset,
which were irrelevant to train our segmentation model, and resized all images and masks to 512x512 pixels.
<br>
<h3>2.3 Train Image Mask Samples</h3>
<b>Train_images_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_masks_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<h3>3 Train TensorFlowFlexUNet Model</h3>
 We trained BraTS-Africa-Glioma-T2W TensorFlowFlexUNet Model by using the 
<a href="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>
<b>Model parameters</b><br>
Defined a small <b>base_filters = 16 </b> and large <b>base_kernels = (11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large num_layers (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
;You may specify your own UNet class derived from our TensorFlowFlexModel
model         = "TensorFlowFlexUNet"
image_width    = 512
image_height   = 512
image_channels = 3
input_normalize = True
normalization  = False
num_classes    = 4
base_filters   = 16
base_kernels   = (11,11)
num_layers     = 8
dropout_rate   = 0.05
dilation       = (1,1)
</pre>
<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>
<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and <a href="./src/dice_coef_multiclass.py">"dice_coef_multiclass"</a>.<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b>Dataset class</b><br>
Specifed <a href="./src/ImageCategorizedMaskDataset.py">ImageCategorizedMaskDataset</a> class.<br>
<pre>
[dataset]
class_name    = "ImageCategorizedMaskDataset"
</pre>
<br>
<b>Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.5
reducer_patience   = 5
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b>RGB Color map</b><br>
Specifed rgb color map dict for BraTS-Africa-Glioma-T2W 1+3 classes.<br>
<pre>
[mask]
mask_datatyoe    = "categorized"
mask_file_format = ".png"
;BraTS-Africa-Glioma-T2W 1+3 classes.
;               NCR(Necrotic Tumor Core):blue, ED (Edema):green, ET (Enhancing Tumor):red
rgb_map = {(0,0,0):0, (0,0,255):1, (0,255,0):2,(255,0,0):3, }
</pre>
<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInferencer.py">epoch_change_infer callback</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>
By using this callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> 
<br> 
<!--
As shown below, early in the model training, the predicted masks from our UNet segmentation model showed 
discouraging results.
 However, as training progressed through the epochs, the predictions gradually improved. 
 <br>
--> 
<b>Epoch_change_inference output at starting (epoch 1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 28,29,30)</b><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/epoch_change_infer_at_middle.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (epoch 58,59,60)</b><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>
In this experiment, the training process was terminated at epoch 60.<br><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/train_console_output_at_epoch60.png" width="1024" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/eval/train_metrics.png" width="520" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/eval/train_losses.png" width="520" height="auto">
<br>
<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W</b> folder, 
and run the following bat file to evaluate TensorFlowUNet model for BraTS-Africa-Glioma-T2W.<br>
<pre>
./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer_aug.config
</pre>
Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/evaluate_console_output_at_epoch60.png" width="1024" height="auto">
<br><br>Image-Segmentation-BraTS-Africa-Glioma-T2W
<a href="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this <b>BraTS-Africa-Glioma-T2W/test</b> was low, and dice_coef_multiclass high as shown below.
<br>
<pre>
categorical_crossentropy,0.0118
dice_coef_multiclass,0.9938
</pre>
<br>
<h3>
5 Inference
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W</b> folder, and run the following bat file to infer segmentation regions for images by the Trained-TensorFlowUNet model for BraTS-Africa-Glioma-T2W.<br>
<pre>
./3.infer.bat
</pre>
This simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer_aug.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks of BraTS-Africa-Glioma-T2W Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the ,
ground truth masks.
<br><br>
<b>class_color_map = {NCR (Necrotic Tumor Core):blue, ED (Edema):green, ET (Enhancing Tumor):red}</b>
<br><br>
<table>
<tr>
<th>Image</th>
<th>Mask (ground_truth)</th>
<th>Inferred-mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/images/10001_131.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/masks/10001_131.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test_output/10001_131.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/images/10002_101.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/masks/10002_101.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test_output/10002_101.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/images/10003_93.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/masks/10003_93.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test_output/10003_93.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/images/10004_86.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/masks/10004_86.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test_output/10004_86.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/images/10005_104.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/masks/10005_104.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test_output/10005_104.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/images/10005_134.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test/masks/10005_134.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/BraTS-Africa-Glioma-T2W/mini_test_output/10005_134.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. The Brain Tumor Segmentation (BraTS) Challenge 2023: Glioma Segmentation in Sub-Saharan Africa Patient 
Population (BraTS-Africa)</b><br>
Maruf Adewole, Jeffrey D. Rudie, Anu Gbadamosi, Oluyemisi Toyobo, Confidence Raymond, Dong Zhang,<br>
Olubukola Omidiji, Rachel Akinola, Mohammad Abba Suwaid, Adaobi Emegoakor, Nancy Ojo, Kenneth Aguh, <br>
Chinasa Kalaiwo, Gabriel Babatunde, Afolabi Ogunleye, Yewande Gbadamosi, Kator Iorpagher, Evan Calabrese,<br>
Mariam Aboian, Marius Linguraru, Jake Albrecht, Benedikt Wiestler, Florian Kofler, Anastasia Janas,<br>
Dominic LaBella, Anahita Fathi Kzerooni, Hongwei Bran Li, Juan Eugenio Iglesias, Keyvan Farahani, <br>
James Eddy, Timothy Bergquist, Verena Chung, Russell Takeshi Shinohara, Walter Wiggins, Zachary Reitman,<br>
Chunhao Wang, Xinyang Liu, Zhifan Jiang, Ariana Familiar, Koen Van Leemput, Christina Bukas, Maire Piraud,<br>
Gian-Marco Conte, Elaine Johansson, Zeke Meier, Bjoern H Menze, Ujjwal Baid, Spyridon Bakas, Farouk Dako,<br>
Abiodun Fatade, Udunna C Anazodo<br>
<a href="https://arxiv.org/pdf/2305.19369">https://arxiv.org/pdf/2305.19369</a>
<br><br>
<b>2. Advancing Precision: A Comprehensive Review of MRI Segmentation Datasets from BraTS Challenges (2012–2025)</b><br>
Beatrice Bonato, Loris Nanni and Alessandra Bertoldo<br>
<a href="https://www.mdpi.com/1424-8220/25/6/1838">https://www.mdpi.com/1424-8220/25/6/1838</a>
<br><br>
<b>3. Multi-class glioma segmentation on real-world data with missing MRI sequences: comparison of three deep learning algorithms
</b><br>
Hugh G. Pemberton, Jiaming Wu, Ivar Kommers, Domenique M. J. Müller, Yipeng Hu, Olivia Goodkin, <br>
Sjoerd B. Vos, Sotirios Bisdas, Pierre A. Robe, Hilko Ardon, Lorenzo Bello, Marco Rossi, <br>
Tommaso Sciortino, Marco Conti Nibali, Mitchel S. Berger, Shawn L. Hervey-Jumper, Wim Bouwknegt,<br>
Wimar A. Van den Brink, Julia Furtner, Seunggu J. Han, Albert J. S. Idema, Barbara Kiesel,<br>
Georg Widhalm, Alfred Kloet, Michiel Wagemakers, Aeilko H. Zwinderman, Sandro M. Krieg, <br>
Emmanuel Mandonnet, Ferran Prados, Philip de Witt Hamer, Frederik Barkhof & Roelant S. Eijgelaar<br>
<a href="https://www.nature.com/articles/s41598-023-44794-0">
https://www.nature.com/articles/s41598-023-44794-0
</a>
<br><br>
<b>4. Training 3D U-Net for Brain Tumor Segmentation Challenge – Medical Imaging</b><br>
Jaykumaran<br>
<a href="https://learnopencv.com/3d-u-net-brats/">https://learnopencv.com/3d-u-net-brats/</a>
<br><br>
<b>5. TensorFlow-FlexUNet-Image-Segmentation-Multiclass-BraTS2023-Subset</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Multiclass-BraTS2023-Subset">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Multiclass-BraTS2023-Subset
</a>
<br><br>
<b>6. TensorFlow-FlexUNet-Image-Segmentation-Multiclass-BraTS2020</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Multiclass-BraTS2020">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Multiclass-BraTS2020
</a>
<br><br>
<b>7. TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-BraTS2019-HGG-LGG-MRI</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-BraTS2019-HGG-LGG-MRI">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-BraTS2019-HGG-LGG-MRI
</a>
<br><br>
<b>8. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model
</a>
<br>
<br>
