from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()

# HuggingFace model
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    temperature=0.2,
    max_new_tokens=300
)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

# Prompt 1: Write report
template = PromptTemplate(
    template="Give me the name, age and city of a fictional person \n  {format_instruction}.",
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

# prompt = template.format()

# # print(prompt)

# result = model.invoke(prompt)
# final_result = parser.parse(result.content)
# print(final_result['name'])
# print(type(final_result))

# latst method

chain = template | model | parser
result = chain.invoke({})
print(result)
