# RAG-BASED-AI

A RAG-based AI teaching assistant that answers questions from your own video lectures. It converts videos to transcripts, embeds them, and retrieves the most relevant chunks to answer a user's query with a local LLM.

## Demo

**Answering a question from the course:**

![Answering a course question](assets/demo1.png)

**Rejecting an unrelated question:**

![Rejecting an unrelated question](assets/demo2.png)

## Tech Stack
- Python, pandas, scikit-learn, joblib
- Whisper (speech-to-text)
- Ollama: `bge-m3` (embeddings), `llama3.2` (LLM)

## Setup
```bash
git clone https://github.com/piyushrathore007/RAG-BASED-AI.git
cd RAG-BASED-AI
pip install -r requirements.txt
ollama pull bge-m3
ollama pull llama3.2
```
Note: ffmpeg must be installed (required for converting video to mp3), and Ollama must be running.

## How to use this on your own data

1. **Collect your videos**: put all video files in a `videos/` folder.
2. **Convert to mp3**: `python video_to_mp3.py`
3. **Convert mp3 to JSON transcripts**: `python mp3_to_json.py`
   (Whisper translates Hindi audio into English text. Edit the `language` / `task` settings in the script for other languages.)
4. **Create embeddings**: `python preprocess_json.py`
   (This creates `embeddings.joblib`, which is not included in the repo.)
5. **Ask questions**: `python process_incoming.py`
   If a question isn't related to your videos (similarity below `THRESHOLD`), the assistant says so instead of guessing.

## Sample Data
Transcripts are not included in this repository, since they would be derived from someone else's course content. Use your own videos to generate them with the steps above.

