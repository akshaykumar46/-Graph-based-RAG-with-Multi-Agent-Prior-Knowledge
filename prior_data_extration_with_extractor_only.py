from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool,ScrapeWebsiteTool
import re
import os
import warnings
import json
import time
from tqdm import tqdm
warnings.filterwarnings('ignore')


os.environ["SERPER_API_KEY"] = "your serper key"
os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]
model = 'gemini/gemini-1.5-flash'
import pandas as pd
from tqdm import tqdm

import json
pk={}
question_df = pd.read_csv("/Users/akshaykumar/Documents/IITD/AIL821/assignment/LLM2401-Assignment/data/benchmark_data/mcq_questions.csv")

for index, row in tqdm(question_df.iterrows(), total=306):
    if index < 150:
        continue
    call =0
    prior_knowledge_extracted=""
    while(prior_knowledge_extracted==""):
        call+=1
        # time.sleep(5)
        print("index=",index,"  call- ",call)


        Extractor = Agent(
            role="Prior Information Extractor",
            goal="search through internet and gather information that helps to solve {question}",
            backstory='''you are assisting a medical student on answering problem {question}.
            To solve the problem, he need an some prior knowledge related to the problem.
            your job is to search through internet and gather information that helps to solve the problem.''',

            allow_delegation=False,
       	verbose=False,
            llm='gemini/gemini-1.5-flash'
        )

        Extraction = Task(
            description=("""
            1. use the {question} to extract entities and relationships. \n
            2. use extracted entities and relationships to come up with prior information for the given problem.\n
            3. Ensure that information are alligned to answer the problem.\n
            4. Prior information should not be more than 10 sentences.\n
            5. IMPORTANT: When using the `Search the internet` tool, make sure inputs is passed as string and not in any other format.
            """
            ),
            tools=[SerperDevTool(),ScrapeWebsiteTool()],
            expected_output="""
            information that can help to solve {question}.
            """,
            agent=Extractor,
        )

        try:
            inputs = {"question":row["text"]}
            crew = Crew(agents=[Extractor],tasks=[Extraction],verbose=False)
            crew.kickoff(inputs=inputs)
            prior_knowledge_extracted = Extraction.output.raw
        except Exception as e:
            print("trying again")
            pass

    pk[index] = prior_knowledge_extracted
    with open("data_so_far.json", "w") as json_file:
        json.dump(pk, json_file, indent=4)
