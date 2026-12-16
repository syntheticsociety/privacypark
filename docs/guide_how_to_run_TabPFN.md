# How to run TabPFN

To run TabPFN, you first need to get access to the model through HuggingFace. You'll need a HuggingFace account. See the original developers' [instructions](https://github.com/PriorLabs/tabpfn).

1. Accept the model's [license terms](https://huggingface.co/Prior-Labs/tabpfn_2_5).
2. Create an access token in your HuggingFace account.
3. Run the following commands in your terminal.

        pixi global install huggingface_hub
        hf auth login

    Follow the instructions and paste the access token when asked.

4. (Optional) Download the TabPFN models for offline use.

        pixi run download-models

5. You should now be able to run TabPFN.
