from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# HuggingFace model
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    temperature=0.2,
    max_new_tokens=300
)

model = ChatHuggingFace(llm=llm)

# Pydantic schema
class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(gt=18, description="Must be greater than 18")
    city: str = Field(description="Name of the city")

#  Parser
parser = PydanticOutputParser(pydantic_object=Person)

#  PromptTemplate (fixed)
template = PromptTemplate(
    template="""
    Generate the name, age, and city of a fictional {place} person.
    {format_instructions}
    """,
    input_variables=["place"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)
# with chain
# chain = template | model | parser

# final_result = chain.invoke({'place':'sri lanka'})

prompt = template.invoke({"place": "Indian"})
print(prompt)

result = model.invoke(prompt)

final_result = parser.parse(result.content)
print(final_result)
