from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv

load_dotenv()

# HuggingFace model
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    temperature=0.2,
    max_new_tokens=300
)

model = ChatHuggingFace(llm=llm)

#  Correct schema
schema = [
    ResponseSchema(name="fact_1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
    ResponseSchema(name="fact_4", description="Fact 4 about the topic"),
]

#  Correct parser creation
parser = StructuredOutputParser.from_response_schemas(schema)

#  Correct prompt
template = PromptTemplate(
    template="""
    Give me facts about {topic}.
    {format_instructions}
    """,
    input_variables=["topic"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

prompt = template.invoke({"topic": "black hole"})

result = model.invoke(prompt)

#  Parse structured output
final_result = parser.parse(result.content)

print(final_result)


# He can't set data validation 
