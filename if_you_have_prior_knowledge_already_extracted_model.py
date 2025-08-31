'''
This script takes the MCQ style questions from the csv file and save the result as another csv file.
Before running this script, make sure to configure the filepaths in config.yaml file.
Command line argument should be either 'gpt-4' or 'gpt-35-turbo'
'''

from torch.cuda import Stream
from kg_rag.utility import *
import sys
import re
import json
from collections import defaultdict

from tqdm import tqdm

from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, ScrapeWebsiteTool
import re
import os
import logging
import contextlib
import io
import warnings
warnings.filterwarnings('ignore')

os.environ["SERPER_API_KEY"] = "your serper api key"
os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]

CHAT_MODEL_ID = sys.argv[1]

QUESTION_PATH = config_data["MCQ_PATH"]
SYSTEM_PROMPT = system_prompts["MCQ_QUESTION"]
CONTEXT_VOLUME = int(config_data["CONTEXT_VOLUME"])
QUESTION_VS_CONTEXT_SIMILARITY_PERCENTILE_THRESHOLD = float(config_data["QUESTION_VS_CONTEXT_SIMILARITY_PERCENTILE_THRESHOLD"])
QUESTION_VS_CONTEXT_MINIMUM_SIMILARITY = float(config_data["QUESTION_VS_CONTEXT_MINIMUM_SIMILARITY"])
VECTOR_DB_PATH = config_data["VECTOR_DB_PATH"]
NODE_CONTEXT_PATH = config_data["NODE_CONTEXT_PATH"]
SENTENCE_EMBEDDING_MODEL_FOR_NODE_RETRIEVAL = config_data["SENTENCE_EMBEDDING_MODEL_FOR_NODE_RETRIEVAL"]
SENTENCE_EMBEDDING_MODEL_FOR_CONTEXT_RETRIEVAL = config_data["SENTENCE_EMBEDDING_MODEL_FOR_CONTEXT_RETRIEVAL"]
TEMPERATURE = config_data["LLM_TEMPERATURE"]
SAVE_PATH = config_data["SAVE_RESULTS_PATH"]


CHAT_DEPLOYMENT_ID = CHAT_MODEL_ID

save_name = "_".join(CHAT_MODEL_ID.split("-"))+"_kg_rag_based_mcq_{mode}.csv"


vectorstore = load_chroma(VECTOR_DB_PATH, SENTENCE_EMBEDDING_MODEL_FOR_NODE_RETRIEVAL)
embedding_function_for_context_retrieval = load_sentence_transformer(SENTENCE_EMBEDDING_MODEL_FOR_CONTEXT_RETRIEVAL)
node_context_df = pd.read_csv(NODE_CONTEXT_PATH)
edge_evidence = False

patterns = {"Anatomy-contains-Anatomy": r"Anatomy (.+?) contains Anatomy ([A-Za-z0-9_.-]+)",
"Anatomy-downregulates-Gene": r"Anatomy (.+?) downregulates Gene ([A-Za-z0-9_.-]+)",
"Anatomy-upregulates-Gene": r"Anatomy (.+?) upregulates Gene ([A-Za-z0-9_.-]+)",
"Anatomy-expresses-Gene": r"Anatomy (.+?) expresses Gene ([A-Za-z0-9_.-]+)",
"Anatomy-isa-Anatomy": r"Anatomy (.+?) isa Anatomy ([A-Za-z0-9_.-]+)",
"Anatomy-partof-Anatomy": r"Anatomy (.+?) partof Anatomy ([A-Za-z0-9_.-]+)",
"AnatomyCellType-isin-Anatomy": r"AnatomyCellType (.+?) isin Anatomy ([A-Za-z0-9_.-]+)",
"AnatomyCellType-isin-CellType": r"AnatomyCellType (.+?) isin CellType ([A-Za-z0-9_.-]+)",
"CellType-isa-CellType": r"CellType (.+?) isa CellType ([A-Za-z0-9_.-]+)",
"CellType-partof-Anatomy": r"CellType (.+?) partof Anatomy ([A-Za-z0-9_.-]+)",
"Compound-affects-mutantGene": r"Compound (.+?) affects mutantGene ([A-Za-z0-9_.-]+)",
"Compound-binds-Protein": r"Compound (.+?) binds Protein ([A-Za-z0-9_.-]+)",
"Compound-binds-ProteinDomain": r"Compound (.+?) binds ProteinDomain ([A-Za-z0-9_.-]+)",
"Compound-causes-SideEffect": r"Compound (.+?) causes SideEffect ([A-Za-z0-9_.-]+)",
"Compound-contraindicates-Disease": r"Compound (.+?) contraindicates Disease ([A-Za-z0-9_.-]+)",
"Compound-downregulates-Gene": r"Compound (.+?) downregulates Gene ([A-Za-z0-9_.-]+)",
"Compound-foundin-Location": r"Compound (.+?) foundin Location ([A-Za-z0-9_.-]+)",
"Compound-interacts-Food": r"Compound (.+?) interacts Food ([A-Za-z0-9_.-]+)",
"Compound-treats-Disease": r"Compound (.+?) treats Disease ([A-Za-z0-9_.-]+)",
"Compound-interacts-Compound": r"Compound (.+?) interacts Compound ([A-Za-z0-9_.-]+)",
"Compound-upregulates-Gene": r"Compound (.+?) upregulates Gene ([A-Za-z0-9_.-]+)",
"CoronavirusProtein-interacts-Protein": r"CoronavirusProtein (.+?) interacts Protein ([A-Za-z0-9_.-]+)",
"Disease-associates-Gene": r"Disease (.+?) associates Gene ([A-Za-z0-9_.-]+)",
"Disease-contains-Disease": r"Disease (.+?) contains Disease ([A-Za-z0-9_.-]+)",
"Disease-isa-Disease": r"Disease (.+?) isa Disease ([A-Za-z0-9_.-]+)",
"Disease-localizes-Anatomy": r"Disease (.+?) localizes Anatomy ([A-Za-z0-9_.-]+)",
"Disease-presents-Symptom": r"Disease (.+?) presents Symptom ([A-Za-z0-9_.-]+)",
"Disease-prevalenceIN-Location": r"Disease (.+?) prevalenceIN Location ([A-Za-z0-9_.-]+)",
"Disease-resembles-Disease": r"Disease (.+?) resembles Disease ([A-Za-z0-9_.-]+)",
"EC-catalyzes-Reaction": r"EC (.+?) catalyzes Reaction ([A-Za-z0-9_.-]+)",
"EC-isa-EC": r"EC (.+?) isa EC ([A-Za-z0-9_.-]+)",
"Food-contains-Compound": r"Food (.+?) contains Compound ([A-Za-z0-9_.-]+)",
"Food-isa-Food": r"Food (.+?) isa Food ([A-Za-z0-9_.-]+)",
"Gene-expressedin-Disease": r"Gene (.+?) expressedin Disease ([A-Za-z0-9_.-]+)",
"Gene-associates-Disease": r"Gene (.+?) associates Disease ([A-Za-z0-9_.-]+)",
"Gene-encodes-Protein": r"Gene (.+?) encodes Protein ([A-Za-z0-9_.-]+)",
"Gene-expressedIN-CellType": r"Gene (.+?) expressedIN CellType ([A-Za-z0-9_.-]+)",
"Gene-expressedIN-Disease": r"Gene (.+?) expressedIN Disease ([A-Za-z0-9_.-]+)",
"Gene-marker_neg-Disease": r"Gene (.+?) marker_neg Disease ([A-Za-z0-9_.-]+)",
"Gene-marker_pos-Disease": r"Gene (.+?) marker_pos Disease ([A-Za-z0-9_.-]+)",
"Gene-participates-BiologicalProcess": r"Gene (.+?) participates BiologicalProcess ([A-Za-z0-9_.-]+)",
"Gene-participates-CellularComponent": r"Gene (.+?) participates CellularComponent ([A-Za-z0-9_.-]+)",
"Gene-participates-MolecularFunction": r"Gene (.+?) participates MolecularFunction ([A-Za-z0-9_.-]+)",
"Gene-participates-Pathway": r"Gene (.+?) participates Pathway ([A-Za-z0-9_.-]+)",
"GeneProduct-downregulates-Gene": r"GeneProduct (.+?) downregulates Gene ([A-Za-z0-9_.-]+)",
"GeneProduct-upregulates-Gene": r"GeneProduct (.+?) upregulates Gene ([A-Za-z0-9_.-]+)",
"KGene-downregulates-Gene": r"KGene (.+?) downregulates Gene ([A-Za-z0-9_.-]+)",
"KGene-upregulates-Gene": r"KGene (.+?) upregulates Gene ([A-Za-z0-9_.-]+)",
"Location-partof-Location": r"Location (.+?) partof Location ([A-Za-z0-9_.-]+)",
"MiRNA-targets-Gene": r"MiRNA (.+?) targets Gene ([A-Za-z0-9_.-]+)",
"OGene-downregulates-Gene": r"OGene (.+?) downregulates Gene ([A-Za-z0-9_.-]+)",
"OGene-upregulates-Gene": r"OGene (.+?) upregulates Gene ([A-Za-z0-9_.-]+)",
"Organism-causes-Disease": r"Organism (.+?) causes Disease ([A-Za-z0-9_.-]+)",
"Organism-isa-Organism": r"Organism (.+?) isa Organism ([A-Za-z0-9_.-]+)",
"Organism-encodes-Protein": r"Organism (.+?) encodes Protein ([A-Za-z0-9_.-]+)",
"Organism-includes-Pathway": r"Organism (.+?) includes Pathway ([A-Za-z0-9_.-]+)",
"Organism-isolatedin-Location": r"Organism (.+?) isolatedin Location ([A-Za-z0-9_.-]+)",
"Organism-responds_to-Compound": r"Organism (.+?) responds_to Compound ([A-Za-z0-9_.-]+)",
"Pathway-contains-Pathway": r"Pathway (.+?) contains Pathway ([A-Za-z0-9_.-]+)",
"Pathway-isa-Pathway": r"Pathway (.+?) isa Pathway ([A-Za-z0-9_.-]+)",
"PharmacologicClass-includes-Compound": r"PharmacologicClass (.+?) includes Compound ([A-Za-z0-9_.-]+)",
"Protein-decreasedin-Disease": r"Protein (.+?) decreasedin Disease ([A-Za-z0-9_.-]+)",
"Protein-expressedIN-CellLine": r"Protein (.+?) expressedIN CellLine ([A-Za-z0-9_.-]+)",
"Protein-expressedIN-CellType": r"Protein (.+?) expressedIN CellType ([A-Za-z0-9_.-]+)",
"Protein-increasedin-Disease": r"Protein (.+?) increasedin Disease ([A-Za-z0-9_.-]+)",
"Protein-interacts-Protein": r"Protein (.+?) interacts Protein ([A-Za-z0-9_.-]+)",
"Protein-interacts-Compound": r"Protein (.+?) interacts Compound ([A-Za-z0-9_.-]+)",
"Protein-has-EC": r"Protein (.+?) has EC ([A-Za-z0-9_.-]+)",
"ProteinDomain-interacts-ProteinDomain": r"ProteinDomain (.+?) interacts ProteinDomain ([A-Za-z0-9_.-]+)",
"ProteinDomain-memberof-ProteinFamily": r"ProteinDomain (.+?) memberof ProteinFamily ([A-Za-z0-9_.-]+)",
"ProteinDomain-partof-Protein": r"ProteinDomain (.+?) partof Protein ([A-Za-z0-9_.-]+)",
"Reaction-consumes-Compound": r"Reaction (.+?) consumes Compound ([A-Za-z0-9_.-]+)",
"Reaction-produces-Compound": r"Reaction (.+?) produces Compound ([A-Za-z0-9_.-]+)",
"Analyte-correlates-Analyte": r"Analyte (.+?) correlates Analyte ([A-Za-z0-9_.-]+)",
"Variant-maps-Gene": r"Variant (.+?) maps Gene ([A-Za-z0-9_.-]+)",
"Variant-belongs-Haplotype": r"Variant (.+?) belongs Haplotype ([A-Za-z0-9_.-]+)",
"Variant-associates-Phenotype": r"Variant (.+?) associates Phenotype ([A-Za-z0-9_.-]+)",
"Variant-associates-Disease": r"Variant (.+?) associates Disease ([A-Za-z0-9_.-]+)",
"Gene-marker-Disease": r"Gene (.+?) marker Disease ([A-Za-z0-9_.-]+)",
"Disease_ontology_identifier_of-is-Gene": r"Disease ontology identifier of (.+?) is ([A-Za-z0-9_.-]+)",
"Compound-treats-Disease": r"Compound (.+?) treats Disease (.+?)"}


MODE = "2"
### MODE 0: Original KG_RAG ###
### MODE 1: jsonlize the context from KG search ###
### MODE 2: Add the prior domain knowledge  ###
### MODE 3: Combine MODE 1 & 2  ###
max_trails_to_fetch_prior_knowledge =3
# logging.basicConfig(
#     filename=f'Mode{MODE}_prior_knowledge_logs.log',  # Log file name
#     level=logging.DEBUG,  # Log level
#     format='%(asctime)s - %(levelname)s - %(message)s'  # Log format
# )
# logger = logging.getLogger






def jsonalize(sentences, patterns=patterns):
    data = {
    "Anatomy": {}, "AnatomyCellType": {}, "CellType": {}, "Compound": {},
    "CoronavirusProtein": {}, "Disease": {}, "EC": {}, "Food": {}, "Gene": {},
    "GeneProduct": {}, "KGene": {}, "Location": {}, "MiRNA": {}, "OGene": {},
    "Organism": {}, "Pathway": {}, "PharmacologicClass": {}, "Protein": {},
    "ProteinDomain": {}, "Reaction": {}, "Analyte": {}, "Variant": {},"Disease_ontology_identifier_of":{}
    }

    for pattern_name, pattern in patterns.items():
            regex = re.compile(pattern)

            for sentence in sentences:
                match = regex.search(sentence)

                if match:
                    # Extract matched entities and relationship
                    entities = match.groups()
                    main_entity, related_entity = entities[0], entities[1]

                    # Parse pattern names to determine main category and relationship
                    parts = pattern_name.split('-')
                    main_category, relationship, related_category = parts[0], parts[1], parts[2]

                    # Initialize the main category and relationship structure if not present
                    if main_entity not in data[main_category]:
                        data[main_category][main_entity] = {}

                    # Structure the relationship under the main entity
                    if relationship not in data[main_category][main_entity]:
                        data[main_category][main_entity][relationship] = []

                    # Append the related entity under the specific relationship
                    data[main_category][main_entity][relationship].append({
                        related_category: related_entity
                    })
    data = {key: val for key,
    val in data.items() if val != {}}
    json_data = json.dumps(data, indent=4)
    print(json_data)
    return json_data

# # Convert to JSON string
# json_str = json.dumps(json_output, indent=4)
# print(json_str)
def main():
    start_time = time.time()
    print(QUESTION_PATH)
    question_df = pd.read_csv(QUESTION_PATH)
    answer_list = []

    for index, row in tqdm(question_df.iterrows(), total=306):
        try:
            question = row["text"]
            if MODE == "0":
                ### MODE 0: Original KG_RAG                     ###
                context = retrieve_context(row["text"], vectorstore, embedding_function_for_context_retrieval, node_context_df, CONTEXT_VOLUME, QUESTION_VS_CONTEXT_SIMILARITY_PERCENTILE_THRESHOLD, QUESTION_VS_CONTEXT_MINIMUM_SIMILARITY, edge_evidence, model_id=CHAT_MODEL_ID)
                enriched_prompt = "Context: "+ context + "\n" + "Question: "+ question
                output = get_Gemini_response(enriched_prompt, SYSTEM_PROMPT, temperature=TEMPERATURE)

            if MODE == "1":
                ### MODE 1: jsonlize the context from KG search ###
                context = retrieve_context(row["text"], vectorstore, embedding_function_for_context_retrieval, node_context_df, CONTEXT_VOLUME, QUESTION_VS_CONTEXT_SIMILARITY_PERCENTILE_THRESHOLD, QUESTION_VS_CONTEXT_MINIMUM_SIMILARITY, edge_evidence, model_id=CHAT_MODEL_ID)
                jsonalized_context = jsonalize(context.split("."))
                # print(jsonalized_context)
                if jsonalized_context=={}:
                    print("couldn't jsonalize the context..Passing as plain context")
                    jsonalized_context = context
                enriched_prompt = "Context in Json form: "+ jsonalized_context + "\n" + "Question: "+ question
                output = get_Gemini_response(enriched_prompt, SYSTEM_PROMPT, temperature=TEMPERATURE)

            if MODE == "2":
                with open("/Users/akshaykumar/Documents/IITD/AIL821/assignment/LLM2401-Assignment/prior_knowledge.json", "r") as read_file:
                    prior_knowledge = json.load(read_file)
                prior_knowledge_extracted=prior_knowledge[str(index)]
                context = retrieve_context(row["text"], vectorstore, embedding_function_for_context_retrieval, node_context_df, CONTEXT_VOLUME, QUESTION_VS_CONTEXT_SIMILARITY_PERCENTILE_THRESHOLD, QUESTION_VS_CONTEXT_MINIMUM_SIMILARITY, edge_evidence, model_id=CHAT_MODEL_ID)
                enriched_prompt = "Context: "+ context+"\n"+ prior_knowledge_extracted + "\n" + "Question: "+ question + "\n Do not return 'none of the above' as response, return the closest possible answer from the list in this case. "
                # with open("prior_knowledge.txt", "a") as f:
                #     f.write(enriched_prompt)
                output = get_Gemini_response(enriched_prompt, SYSTEM_PROMPT, temperature=TEMPERATURE)


            if MODE == "3":
                context = retrieve_context(row["text"], vectorstore, embedding_function_for_context_retrieval, node_context_df, CONTEXT_VOLUME, QUESTION_VS_CONTEXT_SIMILARITY_PERCENTILE_THRESHOLD, QUESTION_VS_CONTEXT_MINIMUM_SIMILARITY, edge_evidence, model_id=CHAT_MODEL_ID)
                jsonalized_context = jsonalize(context.split("."))
                if jsonalized_context=={}:
                    print("couldn't jsonalize the context..Passing as plain context")
                    jsonalized_context = context
                with open("/Users/akshaykumar/Documents/IITD/AIL821/assignment/LLM2401-Assignment/prior_knowledge.json", "r") as read_file:
                    prior_knowledge = json.load(read_file)
                prior_knowledge_extracted=prior_knowledge[str(index)]
                enriched_prompt = "Context: "+ jsonalized_context + "\n"+ prior_knowledge_extracted + "Question: "+ question + "\n" + "IMPORTANT: Do not return 'none of the above' return closest answer from the options"
                output = get_Gemini_response(enriched_prompt, SYSTEM_PROMPT, temperature=TEMPERATURE)

            answer_list.append((row["text"], row["correct_node"], output))

        except Exception as e:
            print("Error in processing question: ", row["text"])
            print("Error: ", e)
            answer_list.append((row["text"], row["correct_node"], "Error"))


    answer_df = pd.DataFrame(answer_list, columns=["question", "correct_answer", "llm_answer"])
    output_file = os.path.join(SAVE_PATH, f"{save_name}".format(mode=MODE),)
    answer_df.to_csv(output_file, index=False, header=True)
    print("Save the model outputs in ", output_file)
    print("Completed in {} min".format((time.time()-start_time)/60))



if __name__ == "__main__":
    main()
