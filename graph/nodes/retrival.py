from graph.state import State
import json
import requests
import os
from dotenv import load_dotenv

def call_api(state: State):
    load_dotenv()
    api_key = os.getenv("api_key_ragflow")

    api_url='https://ragflow.everlearners.io/api/v1/retrieval'
    

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    prompt={
        'question': state['prompt'],
        'dataset_ids': ['b11d8728a03011f092c06ab5872eab3f'],#state.get('dataset_ids', []),
        'document_ids': state.get('doc_ids', [])
    }

    response = requests.post(api_url, headers=headers, json=prompt)
    context_text = json.dumps(response.json(), ensure_ascii=False)
    return {'context': context_text}

if __name__ == "__main__":
    test_state = {
        'prompt': 'What is the capital of France?',
        'dataset_ids': ['b11d8728a03011f092c06ab5872eab3f'],
        'doc_ids': []
    }
    result = call_api(test_state)
    print(result)