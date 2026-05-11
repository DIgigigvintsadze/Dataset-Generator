import gradio as gr
import json
import pandas as pd
from typing import List, Dict
import os
from dotenv import load_dotenv
import tempfile

load_dotenv()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

from anthropic import Anthropic

def get_anthropic_client():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY missing")
    return Anthropic(api_key=api_key)


def generate_synthetic_data(
    api_key: str,
    schema_description: str,
    num_records: int
    ) -> tuple:
   
    # Create client
    client = Anthropic(api_key=api_key)
        
        
    prompt = f"""Generate {num_records} synthetic data records based on the following schema:

{schema_description}

Requirements:
1. Return ONLY a valid JSON array of objects
2. Each object should be one record matching the schema
3. Make the data realistic and diverse
4. Ensure data types are appropriate (strings, numbers, booleans, dates, etc.)
5. Do not include any explanation, only the JSON array

Generate exactly {num_records} records."""

        # Call Claude API with explicit parameters
    message = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=4096,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
        
    # Extract the response
    response_text = message.content[0].text
        
    # Try to parse JSON from the response
    # Sometimes Claude might wrap it in markdown code blocks
    if "```json" in response_text:
        json_str = response_text.split("```json")[1].split("```")[0].strip()
    elif "```" in response_text:
        json_str = response_text.split("```")[1].split("```")[0].strip()
    else:
        json_str = response_text.strip()
        
    # Parse JSON
    data = json.loads(json_str)
        
    # Convert to DataFrame
    df = pd.DataFrame(data)
        
    # Save to temporary CSV file with proper path
    fd, temp_path = tempfile.mkstemp(suffix='.csv', prefix='synthetic_data_')
    os.close(fd)  # Close the file descriptor
        
    # Write CSV to the temp file
    df.to_csv(temp_path, index=False)
        
    status = f"✅ Successfully generated {len(df)} records!"
    return df, status, temp_path

    

# Create Gradio Interface
def create_interface():
    with gr.Blocks(title="Synthetic Dataset Generator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🤖 Synthetic Dataset Generator
        ### Powered by Claude 3 Haiku
        
        Create custom synthetic datasets by describing your schema. Claude will generate realistic data matching your specifications.
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Show API key input only if not found in environment
                if not ANTHROPIC_API_KEY:
                    api_key_input = gr.Textbox(
                        label="Anthropic API Key",
                        type="password",
                        placeholder="sk-ant-...",
                        info="API key not found in .env file"
                    )
                else:
                    api_key_input = gr.Textbox(
                        label="Anthropic API Key",
                        type="password",
                        value=ANTHROPIC_API_KEY,
                        placeholder="Loaded from .env",
                        info="✅ API key loaded from environment",
                        interactive=False
                    )
                
                schema_input = gr.Textbox(
                    label="Data Schema Description",
                    placeholder="""Example: Generate customer data with:
- name (full name)
- email (valid email address)
- age (between 18-80)
- city (US cities)
- purchase_amount (between $10-$1000)
- join_date (dates in 2023-2024)""",
                    lines=10
                )
                
                num_records = gr.Slider(
                    minimum=1,
                    maximum=50,
                    value=10,
                    step=1,
                    label="Number of Records"
                )
                
                generate_btn = gr.Button("Generate Dataset", variant="primary")
            
            with gr.Column(scale=2):
                status_output = gr.Textbox(label="Status", lines=2)
                dataframe_output = gr.Dataframe(
                    label="Generated Dataset",
                    wrap=True
                )
                csv_output = gr.File(label="Download CSV", type="filepath")
        

        def generate_wrapper(api_key, schema, num_rec):
            # Use environment API key if available, otherwise use input
            final_api_key = ANTHROPIC_API_KEY or api_key
            
            if not final_api_key:
                return None, "❌ Please provide your Anthropic API key (either in .env file or input field)", None
            if not schema:
                return None, "❌ Please describe your data schema", None
            
            # For larger datasets, use batch generation
            return generate_synthetic_data(final_api_key, schema, num_rec)
        
        generate_btn.click(
            fn=generate_wrapper,
            inputs=[api_key_input, schema_input, num_records],
            outputs=[dataframe_output, status_output, csv_output]
        )

    return demo

demo = create_interface()
demo.launch()