# Document Intelligence Pipeline

Extract structured data from invoice/receipt images using a VLM, with Pydantic validation and automatic retry on failure.


## Pipeline Workflow
```
Image → Classify (invoice/receipt) → Extract → Validate (Pydantic) → Clean JSON
                                      ↓
                              Retry on failure
```

## Get your api key from 
[console.groq.com/keys](https://console.groq.com/keys)

## Quick Start 
```
pip install pydantic groq
replace 'YOUR_GROQ_API_KEY' in `API_KEY = "YOUR_GROQ_API_KEY" with your own groq api key
```

## Run 
``` python doc_pipeline.py image.png ```
