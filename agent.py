import os
import sys
import subprocess
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain.agents import AgentExecutor, create_react_agent

# ------------------ TOOLS DEFINITION ------------------

@tool
def write_workspace_file(filename: str, content: str) -> str:
    """Writes string content to a file in the workspace directory.
    Use this tool to save python scripts, tests, or other files.
    'filename' must be a relative path (e.g. 'calculator.py')."""
    try:
        # Prevent escaping workspace
        safe_filename = os.path.basename(filename)
        with open(safe_filename, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Successfully wrote file: {safe_filename}"
    except Exception as e:
        return f"Error writing file: {str(e)}"

@tool
def read_workspace_file(filename: str) -> str:
    """Reads the contents of a file in the workspace directory.
    Use this to inspect written scripts or code files.
    'filename' must be a relative path (e.g. 'calculator.py')."""
    try:
        safe_filename = os.path.basename(filename)
        if not os.path.exists(safe_filename):
            return f"Error: File '{safe_filename}' does not exist."
        with open(safe_filename, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"

@tool
def execute_python_code(code: str) -> str:
    """Executes a Python code block locally and returns the stdout and stderr.
    Use this to run written code and verify its output, logs, or error statements.
    'code' must contain the full python snippet to run."""
    # Write code to a temp file and execute it
    temp_file = "_temp_exec.py"
    try:
        with open(temp_file, 'w', encoding='utf-8') as f:
            f.write(code)
        
        result = subprocess.run(
            [sys.executable, temp_file],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        output = ""
        if result.stdout:
            output += f"STDOUT:\n{result.stdout}\n"
        if result.stderr:
            output += f"STDERR:\n{result.stderr}\n"
            
        if not output:
            output = "Execution completed successfully with no output."
            
        return output
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out after 30 seconds."
    except Exception as e:
        return f"Error executing code: {str(e)}"
    finally:
        if os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except:
                pass

# Gather tools list
tools = [write_workspace_file, read_workspace_file, execute_python_code]

# ------------------ LLM LOADER HELPER ------------------

def load_llm():
    backend = os.environ.get("AGENT_BACKEND", "openai").lower()
    
    if backend == "openai":
        print("Using OpenAI Chat Model...")
        # Check API key
        if not os.environ.get("OPENAI_API_KEY"):
            print("Warning: OPENAI_API_KEY environment variable not found.")
            print("Please set OPENAI_API_KEY or switch to Ollama backend by setting: set AGENT_BACKEND=ollama")
        
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model="gpt-4o", temperature=0)
        except ImportError:
            # Fallback to community OpenAI chat model
            try:
                from langchain_community.chat_models import ChatOpenAI
                return ChatOpenAI(temperature=0)
            except ImportError:
                print("Error: Could not import ChatOpenAI. Run 'pip install langchain-openai'")
                sys.exit(1)
                
    elif backend == "ollama":
        model_name = os.environ.get("OLLAMA_MODEL", "llama3")
        print(f"Using Ollama Chat Model: {model_name}...")
        try:
            # Use community Ollama class
            from langchain_community.chat_models import ChatOllama
            return ChatOllama(model=model_name, temperature=0)
        except ImportError:
            print("Error: Could not import ChatOllama from langchain_community.")
            sys.exit(1)
            
    elif backend == "huggingface" or backend == "local":
        print("Using Local HuggingFace Pipeline...")
        # Check if local fine-tuned adapter is available
        model_id = "./llama3_code_alpaca_lora"
        if not os.path.exists(model_id) or len(os.listdir(model_id)) == 0:
            # Fallback to base model
            model_id = "unsloth/llama-3-8b-Instruct"
            
        print(f"Loading local weights from: {model_id}...")
        try:
            from langchain_community.llms import HuggingFacePipeline
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
            import torch
            
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            # Use float16 or float32 depending on CUDA
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            device = 0 if torch.cuda.is_available() else -1
            
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto" if torch.cuda.is_available() else None,
                torch_dtype=torch_dtype
            )
            
            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=512,
                temperature=0.1,
                device=device
            )
            return HuggingFacePipeline(pipeline=pipe)
        except Exception as e:
            print(f"Error loading local HuggingFace model: {str(e)}")
            sys.exit(1)
            
    else:
        print(f"Error: Unknown backend '{backend}'. Supported: 'openai', 'ollama', 'huggingface'")
        sys.exit(1)

# ------------------ AGENT SETUP ------------------

# Inline Prompt Template matching standard LangChain ReAct expectations
# offline-friendly and doesn't require pulling from langchain hub
REACT_PROMPT_TEMPLATE = """You are a helpful AI software engineer. You write high-quality code to solve programming tasks.
To accomplish your goals, you have access to the following tools:

{tools}

Use the following format:

Question: the input task you must solve
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat multiple times)
Thought: I now know the final answer
Final Answer: the final explanation of what you did, including the success verification and code snippet.

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

def main():
    llm = load_llm()
    
    prompt = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)
    
    # Create the ReAct agent
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    
    # Create the agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=10
    )
    
    print("\n=======================================================")
    print("LangChain Coding Agent is Ready!")
    print("=======================================================")
    print("Ask the agent to perform a task. Example prompts:")
    print(" - 'Write a python script that prints prime numbers up to 50, run it, and show me the output.'")
    print(" - 'Create a file named calculator.py with sum and sub functions, write code to test it, run it and report.'")
    print("Type 'exit' or 'quit' to end the session.\n")
    
    while True:
        try:
            user_input = input("Agent User > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                break
                
            print(f"\nProcessing task: {user_input}\n")
            response = agent_executor.invoke({"input": user_input})
            print("\n================ RESULT ================")
            print(response.get("output", "No response output received."))
            print("========================================\n")
            
        except KeyboardInterrupt:
            print("\nSession interrupted.")
            break
        except Exception as e:
            print(f"\nAn error occurred: {str(e)}\n")

if __name__ == "__main__":
    main()
