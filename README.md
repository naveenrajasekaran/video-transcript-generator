# Local Meeting Transcription & Analysis Tool

A high-accuracy, **fully offline** meeting transcription tool built with `faster-whisper` (CTranslate2) that provides comprehensive meeting analysis without relying on any cloud APIs or paid services.

## 🚀 Features

- **🎯 Maximum Accuracy**: Uses `faster-whisper` with optimized settings for English transcription
- **🔒 Fully Local**: No internet required, no API keys, no data sent to external services
- **🎬 Multi-Format Support**: Handles audio (.wav, .mp3, .flac, .m4a, .ogg) and video (.mp4, .mov, .mkv, .avi, .webm)
- **👥 Optional Speaker Diarization**: Identify different speakers using `pyannote.audio` (requires Hugging Face token)
- **📊 Comprehensive Analysis**: Talk time, word counts, filler word detection, keyword extraction, and more
- **📝 Multiple Outputs**: TXT, SRT, VTT, JSON with full metadata and timestamps
- **⚡ Deterministic**: Reproducible results for evaluation and comparison
- **🖥️ macOS Optimized**: Built specifically for macOS with Homebrew integration

## 🛠️ Installation

### 1. System Dependencies

**Install ffmpeg (required for media processing):**
```bash
brew install ffmpeg
```

### 2. Python Dependencies

**Install Python packages:**
```bash
pip install -r requirements.txt
```

**Or install manually:**
```bash
pip install faster-whisper rich tqdm soundfile numpy ffmpeg-python
```

### 3. Optional: Speaker Diarization

**For speaker identification, set your Hugging Face token:**
```bash
export HUGGINGFACE_TOKEN="your_token_here"
```

**Get a token from:** https://huggingface.co/settings/tokens

## 🎯 Quick Start

### Basic Transcription
```bash
# Transcribe a single file
python transcribe_meeting.py meeting.mov

# Process all media in a directory
python transcribe_meeting.py /path/to/recordings --batch
```

### Advanced Usage
```bash
# High-accuracy transcription with diarization
python transcribe_meeting.py meeting.mov \
  --model large-v3 \
  --diarize \
  --max-speakers 3 \
  --output-dir ./results

# Custom formats and settings
python transcribe_meeting.py meeting.mov \
  --formats txt json \
  --temperature 0.0 \
  --beam-size 5 \
  --best-of 5
```

## 📋 Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `path` | Media file or directory to process | Required |
| `--output-dir` | Output directory | `./transcripts` |
| `--model` | Whisper model size | `large-v3` |
| `--device` | Device to use | `cpu` |
| `--formats` | Output formats | `txt srt vtt json` |
| `--diarize` | Enable speaker diarization | `False` |
| `--max-speakers` | Max speakers for diarization | `5` |
| `--batch` | Process all media in directory | `False` |
| `--temperature` | Sampling temperature | `0.0` |
| `--beam-size` | Beam search size | `5` |
| `--best-of` | Number of best candidates | `5` |
| `--no-word-timestamps` | Disable word timestamps | `False` |

### Model Options
- `tiny`: Fastest, lowest accuracy
- `base`: Good balance of speed/accuracy
- `small`: Better accuracy, moderate speed
- `medium`: High accuracy, slower
- `large-v3`: **Highest accuracy** (recommended)

## 📁 Output Files

For each input file, the tool generates:

### Transcript Files
- **`filename.txt`** - Plain text transcript
- **`filename.srt`** - SRT subtitle format
- **`filename.vtt`** - WebVTT format
- **`filename.json`** - Full metadata with segments

### Analysis Files
- **`filename_analysis.json`** - Detailed meeting analysis
- **`filename_analysis.csv`** - Summary statistics in CSV format

### JSON Output Structure
```json
{
  "metadata": {
    "filename": "meeting.mov",
    "duration": 1800.5,
    "model": "large-v3",
    "diarization_enabled": true
  },
  "segments": [
    {
      "start": 0.0,
      "end": 5.2,
      "text": "Hello everyone, welcome to our meeting.",
      "speaker": "SPEAKER_00",
      "words": [
        {
          "word": "Hello",
          "start": 0.0,
          "end": 0.5,
          "probability": 0.99
        }
      ]
    }
  ]
}
```

## 📊 Meeting Analysis Features

### Core Metrics
- **Total Duration**: Meeting length in seconds
- **Word Count**: Total transcribed words
- **Words Per Minute**: Speaking rate
- **Segment Count**: Number of transcription segments
- **Average Segment Length**: Typical segment duration

### Speaker Analysis (with diarization)
- **Talk Time**: Duration per speaker
- **Word Count**: Words spoken per speaker
- **Speaking Rate**: Words per minute per speaker
- **Segment Distribution**: Segments per speaker

### Content Analysis
- **Filler Word Detection**: Counts of "um", "uh", "like", etc.
- **Keyword Extraction**: Most frequent meaningful words
- **Language Detection**: Automatic language identification

## 🔧 Configuration

### Environment Variables
```bash
# Optional: Enable speaker diarization
export HUGGINGFACE_TOKEN="hf_..."

# Optional: Set compute device
export CUDA_VISIBLE_DEVICES=0  # For GPU usage
```

### Performance Tuning
```bash
# For faster processing (lower accuracy)
python transcribe_meeting.py file.mov --model small

# For maximum accuracy (slower)
python transcribe_meeting.py file.mov --model large-v3 --beam-size 10 --best-of 10

# For GPU acceleration (if available)
python transcribe_meeting.py file.mov --device cuda
```

## 📈 Accuracy Optimization

### Recommended Settings for Maximum Accuracy
```bash
python transcribe_meeting.py meeting.mov \
  --model large-v3 \
  --temperature 0.0 \
  --beam-size 5 \
  --best-of 5 \
  --device cpu
```

### Deterministic Behavior
- **Temperature 0.0**: Ensures reproducible results
- **Fixed Seeds**: Random seeds set for consistency
- **VAD Filtering**: Voice Activity Detection for cleaner segments

## 🆘 Troubleshooting

### Common Issues

**1. "ffmpeg not found"**
```bash
brew install ffmpeg
```

**2. "faster-whisper not installed"**
```bash
pip install faster-whisper
```

**3. "No module named 'rich'**
```bash
pip install rich
```

**4. Memory Issues**
```bash
# Use smaller model
python transcribe_meeting.py file.mov --model small

# Process shorter files
# Close other applications
```

**5. Diarization Fails**
```bash
# Check token is set
echo $HUGGINGFACE_TOKEN

# Verify pyannote.audio is installed
pip install pyannote.audio
```

### Performance Tips

- **CPU Usage**: Default `--device cpu` works well on modern Macs
- **Model Selection**: `large-v3` for accuracy, `small` for speed
- **Batch Processing**: Use `--batch` for multiple files
- **Output Formats**: Select only needed formats with `--formats`

## 🔍 Example Workflows

### 1. Quick Meeting Review
```bash
# Generate basic transcript and analysis
python transcribe_meeting.py meeting.mov --formats txt json
```

### 2. Professional Subtitles
```bash
# Create SRT and VTT for video editing
python transcribe_meeting.py meeting.mov --formats srt vtt
```

### 3. Research Analysis
```bash
# Full analysis with speaker identification
python transcribe_meeting.py meeting.mov \
  --diarize \
  --max-speakers 10 \
  --formats json
```

### 4. Batch Processing
```bash
# Process all recordings in a folder
python transcribe_meeting.py /recordings --batch --model medium
```

## 🏗️ Architecture

The tool is built with a modular architecture:

- **`MediaProcessor`**: Handles file validation and ffmpeg integration
- **`WhisperTranscriber`**: Manages faster-whisper transcription
- **`SpeakerDiarizer`**: Optional speaker identification
- **`MeetingAnalyzer`**: Generates insights and statistics
- **`OutputGenerator`**: Creates multiple output formats

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Additional output formats
- More analysis metrics
- Performance optimizations
- Additional language support
- Integration with other tools

## 📄 License

This tool is open source and available under the MIT License.

## 🙏 Acknowledgments

- **faster-whisper**: High-performance Whisper implementation
- **pyannote.audio**: Speaker diarization capabilities
- **ffmpeg**: Media processing foundation
- **Rich**: Beautiful terminal output

---

**Built for macOS users who need professional-quality, offline meeting transcription with comprehensive analysis.** 