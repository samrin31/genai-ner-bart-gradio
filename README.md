## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

## NAME: Samrin T
## REG NO: 212225100042

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:
Identifying important information such as names of people, organizations, and locations from large amounts of unstructured text manually is time-consuming and inefficient. Therefore, an automated system is required to recognize and classify named entities from text using Natural Language Processing (NLP) techniques. This experiment aims to develop an interactive NER application using a fine-tuned BERT model through the Hugging Face API and deploy it using Gradio.

### DESIGN STEPS:

#### STEP 1: Import Libraries and Configure API
Import the required Python libraries such as Gradio, Requests, OS, and JSON. Load the Hugging Face API key and configure the API endpoint to access the pretrained NER model.

#### STEP 2:Implement Named Entity Recognition
Define a function to send the input text to the Hugging Face Inference API. Process the returned response to identify and classify named entities such as persons, organizations, and locations. Merge subword tokens where necessary to obtain complete entity names.

#### STEP 3:Develop and Deploy the Gradio Interface
Create an interactive Gradio interface using gr.Interface(). Configure a textbox to accept user input and a highlighted text component to display the recognized entities. Launch the application for user interaction and evaluation.

### PROGRAM:
```
import os
import io
from IPython.display import Image, display, HTML
from PIL import Image
import base64 
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
hf_api_key = os.environ['HF_API_KEY']
# Helper function
import requests, json

#Summarization endpoint
def get_completion(inputs, parameters=None,ENDPOINT_URL=os.environ['HF_API_SUMMARY_BASE']): 
    headers = {
      "Authorization": f"Bearer {hf_api_key}",
      "Content-Type": "application/json"
    }
    data = { "inputs": inputs }
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.request("POST",
                                ENDPOINT_URL, headers=headers,
                                data=json.dumps(data)
                               )
    return json.loads(response.content.decode("utf-8"))
import gradio as gr
def summarize(input):
    output = get_completion(input)
    return output[0]['summary_text']
    
gr.close_all()
demo = gr.Interface(fn=summarize, inputs="text", outputs="text")
demo.launch(share=True, server_port=int(os.environ['PORT1']))
API_URL = os.environ['HF_API_NER_BASE'] #NER endpoint
text = "My name is Andrew, I'm building DeepLearningAI and I live in California"
get_completion(text, parameters=None, ENDPOINT_URL= API_URL)
def ner(input):
    output = get_completion(input, parameters=None, ENDPOINT_URL=API_URL)
    return {"text": input, "entities": output}

gr.close_all()
demo = gr.Interface(fn=ner,
                    inputs=[gr.Textbox(label="Text to find entities", lines=2)],
                    outputs=[gr.HighlightedText(label="Text with entities")],
                    title="NER with dslim/bert-base-NER",
                    description="Find entities using the `dslim/bert-base-NER` model under the hood!",
                    allow_flagging="never",
                    #Here we introduce a new tag, examples, easy to use examples for your application
                    examples=["My name is Andrew and I live in California", "My name is Poli and work at HuggingFace"])
demo.launch(share=True, server_port=int(os.environ['PORT3']))
def merge_tokens(tokens):
    merged_tokens = []
    for token in tokens:
        if merged_tokens and token['entity'].startswith('I-') and merged_tokens[-1]['entity'].endswith(token['entity'][2:]):
            # If current token continues the entity of the last one, merge them
            last_token = merged_tokens[-1]
            last_token['word'] += token['word'].replace('##', '')
            last_token['end'] = token['end']
            last_token['score'] = (last_token['score'] + token['score']) / 2
        else:
            # Otherwise, add the token to the list
            merged_tokens.append(token)

    return merged_tokens

def ner(input):
    output = get_completion(input, parameters=None, ENDPOINT_URL=API_URL)
    merged_tokens = merge_tokens(output)
    return {"text": input, "entities": merged_tokens}

gr.close_all()
demo = gr.Interface(fn=ner,
                    inputs=[gr.Textbox(label="Text to find entities", lines=2)],
                    outputs=[gr.HighlightedText(label="Text with entities")],
                    title="NER with dslim/bert-base-NER",
                    description="Find entities using the `dslim/bert-base-NER` model under the hood!",
                    allow_flagging="never",
                    examples=["My name is Andrew, I'm building DeeplearningAI and I live in California", "My name is Poli, I live in Vienna and work at HuggingFace"])

demo.launch(share=True, server_port=int(os.environ['PORT4']))
gr.close_all()
```
### OUTPUT:
<img width="1042" height="847" alt="WhatsApp Image 2026-12-01 at 4 05 22 PM" src="https://github.com/user-attachments/assets/0426c324-39df-4ac0-ad96-1c9481a47ed1" />
<img width="1038" height="877" alt="WhatsApp Image 2026-12-01 at 4 05 23 PM" src="https://github.com/user-attachments/assets/e5173723-c937-40ab-a77d-6b3380c955fa" />
<img width="1037" height="880" alt="WhatsApp Image 2026-12-01 at 4 05 23 PM (1)" src="https://github.com/user-attachments/assets/0ba87461-1d3c-49ee-8a02-2f452b702c15" />


### RESULT:
Thus, a prototype Named Entity Recognition application was developed successfully using the Hugging Face dslim/bert-base-NER model and Gradio framework. The application identifies and classifies named entities from user-provided text and presents the results through an interactive interface.
