# Aphasia and dyslexia reconstruction models 

## Overview
Here we present a first-edition pipeline of our bespoke aphasia and dyslexia reconstruction methods for the Spanish language.
For aphasia, the preprocessing notebook cleans the transcripts extracted from AphasiaBank and outputs a .txt file which can then be fed to the model for reconstruction.

The aphasia reconstruction architecture uses Mistral-7B - the smallest version of the Mistral family of models, so expect modest results for now. In the “requirements_aphasia.txt” folder you can find the list of dependencies that need to be installed prior to running the model. 

For dyslexia, first you will have to extract the data that will be fed to the synthetic data generation algorithm. In our case, we use a dataset of Spanish movie subtitles and extract 1000 random sentences that we then test our system on. The synthetic data can then be given to the “language-tool” model for reconstruction.
It is important to mention that the generation algorithm is in its prototype phase, and therefore might not accurately reflect authentic dyslexic sentences written by real humans. The error probabilities were based on the work of Rello et al. (2016); however, we did not consult with professionals in the field to more accurately fine-tune our algorithm. This is a limitation we aim to rectify in the future.

Lastly, we provide a demo of a Spanish dyslexia reconstruction model. Upon running the cell, the user will be free to input any word or sentence and see how the model performs in reconstructing it. Bear in mind that this architecture uses the “bert-base-spanish-wwm-cased“ model, and will therefore not perform as well as the “language-tool” model described above.

The dependencies needed to run the model can be found in the “requirements_dyslexia.txt” folder. 

## Dataset

We are not allowed to share the aphasia data publicly. To test the model, you will have to request access to AphasiaBank via their website. After approval, you can update the prompt and test the model on any available language in the dataset (14 in total). As for the dyslexia data, although we opted to use Spanish movie subtitles, this is not an obligation; feel free to use any publicly available dataset you wish, and run it through the synthetic data generation algorithm. Alternatively, if you simply want a quick preview of the idea behind our work, you can test the “demo.py” code, which does not require loading in any dataset prior to running. 
