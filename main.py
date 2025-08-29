import os
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, function_tool
from agents.run import RunConfig
from dotenv import load_dotenv
from openai.types.responses import ResponseTextDeltaEvent
from tavily import TavilyClient

load_dotenv()


gemini_api_key = os.getenv("GEMINI_API_KEY")
tavily_api = os.getenv("Tavily_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not perfectly set")

external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)


tavily_client = TavilyClient(
    api_key=tavily_api
    )

@function_tool
def search_tool(query:str):
    print("Search TOOL :::::")
    response = tavily_client.search(query)
    return response


def main():
    print("Welcome: ")

    agent = Agent(
        name="Smart assistant",
        instructions="""You are a helpful assistant.
        If user ask to any query which need search so you use search tool and give answer.
        Give answer smartly and calmly.
        Answer Tone is user friendly""",
        model=model,
        tools=[search_tool],
    )

    
    while True:
        user_question = input("What is your question: ")
        result = Runner.run_sync(agent,user_question,run_config=config)
        Output = result.final_output
        print(Output)
        
        
        if user_question.lower() in ["exit", "quit", "bye"]:
            print("Agent: Goodbye! 👋")
            break


if __name__ == "__main__":
    main()