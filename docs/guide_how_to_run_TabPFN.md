# How to run TabPFN

To run TabPFN, you first need to get access to the model through HuggingFace, as per the original developers' [instructions](https://github.com/PriorLabs/tabpfn). You'll need a HuggingFace account.
  1. Accept the model's [license terms](https://huggingface.co/Prior-Labs/tabpfn_2_5).
  2. Create an access token in your HuggingFace account, in read mode.
  3. In terminal, run
      ```bash
      pixi global install huggingface_hub
      hf auth login
      ```
      and follow the instructions. You'll be prompted to copy the access token from HuggingFace.

  4. (Optional) Download the TabPFN models for offline use:
      ```bash
      pixi run download-models
      ```
  
  5. You should now be able to run TabPFN!
