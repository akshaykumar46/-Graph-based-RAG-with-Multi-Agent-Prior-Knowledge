# KG_RAG with additonal improvements

## Table of Contents
1. [Requirements](#requirements)
2. [Usage](#usage)

---

## Requirements

- Python as same as specified in original KG-RAG Repository
- Libraries specified in `working_requirements.txt`
- Need to add `SERPER_API_KEY` in `kg_rag.rag_based_generation.GPT.run_mcq_qa.py`


## Running the project
First, clone the project repository to your local machine:
Make sure you have changed the MODE according to your requirement in `kg_rag.rag_based_generation.GPT.run_mcq_qa.py`

```bash
sh run_gemini.sh
```
## If you already have extracted prior data
```bash
if_you_have_prior_knowledge_already_extracted_model.py
```
replace this file with the original file in `kg_rag.rag_based_generation.GPT.run_mcq_qa.py`

## If you want to extract the data from extractor only without using verifier
```bash
prior_data_extration_with_extractor_only.py
```
run this file for this, but make sure to fill `gemini_api_key` and `serper_dev_api_key` in the file
