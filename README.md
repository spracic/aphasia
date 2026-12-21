# Aphasia and dyslexia reconstruction models 

Here we present a first-edition pipeline of our bespoke aphasia and dyslexia reconstruction methods for the Spanish language.
For aphasia, the preprocessing notebook cleans the transcripts extracted from AphasiaBank and outputs a .txt file which can then be fed to the model for reconstruction.

We present two methods for reconstruction: zero-shot and one-shot prompting, as outlined in our initial paper. In the “requirements_aphasia.txt” folder you can find the list of dependencies that need to be installed prior to running the model. 

For dyslexia, first you will have to extract the data that will be fed to the synthetic data generation algorithm. In our case, we use the 
