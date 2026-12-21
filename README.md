# Aphasia and dyslexia reconstruction models 

Here we present a first-edition pipeline of our bespoke aphasia and dyslexia reconstruction methods for the Spanish language.
For aphasia, the preprocessing notebook cleans the transcripts extracted from AphasiaBank and outputs a .txt file which can then be fed to the model for reconstruction.

We present two methods for reconstruction: zero-shot and one-shot prompting, as outlined in our initial paper. In the “requirements_aphasia.txt” folder you can find the list of dependencies that need to be installed prior to running the model. 

For dyslexia, first you will have to extract the data that will be fed to the synthetic data generation algorithm. In our case, we use a dataset of Spanish movie subtitles and extract 1000 random sentences that we then test our system on. This is not an obligation; feel free to use any dataset you wish. The synthetic data can then be given to the “language-tool” model for reconstruction.

Lastly, we provide a demo of a Spanish dyslexia reconstruction model. Upon running the cell, the user will be free to input any word or sentence and see how the model performs in reconstructing it. Bear in mind that this architecture uses the “bert-base-spanish-wwm-cased“ model, and will therefore not perform as well as the “language-tool” model described above.

The dependencies needed to run the model can be found in the “requirements_dyslexia.txt” folder. 
