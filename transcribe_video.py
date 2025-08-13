#!/usr/bin/env python3
"""
Local Meeting Transcription and Analysis Tool

A high-accuracy, offline transcription tool using faster-whisper with optional
speaker diarization and comprehensive meeting analysis.

Features:
- High-accuracy transcription using faster-whisper (CTranslate2)
- Optional speaker diarization with pyannote.audio
- Multiple output formats (TXT, SRT, VTT, JSON)
- Comprehensive meeting analysis (talk time, keywords, filler words)
- Fully local operation with deterministic behavior
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from tqdm import tqdm

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)]
)
logger = logging.getLogger("transcribe_meeting")

# Rich console for pretty output
console = Console()

# Supported media extensions
SUPPORTED_EXTENSIONS = {
    '.wav', '.mp3', '.flac', '.m4a', '.ogg',  # Audio
    '.mp4', '.mov', '.mkv', '.avi', '.webm'   # Video
}

# Filler words to detect
FILLER_WORDS = [
    "um", "uh", "er", "ah", "like", "you know", "kind of", "sort of",
    "basically", "actually", "literally", "obviously", "right", "so"
]

class TranscriptionError(Exception):
    """Custom exception for transcription errors"""
    pass

class MediaProcessor:
    """Handles media file processing and validation"""
    
    def __init__(self):
        self.ffmpeg_available = self._check_ffmpeg()
    
    def _check_ffmpeg(self) -> bool:
        """Check if ffmpeg is available"""
        try:
            import subprocess
            result = subprocess.run(['ffmpeg', '-version'], 
                                  capture_output=True, text=True, timeout=5)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
            return False
    
    def get_media_info(self, file_path: Path) -> Dict:
        """Get media file information using ffmpeg"""
        if not self.ffmpeg_available:
            raise TranscriptionError("ffmpeg not found. Install with: brew install ffmpeg")
        
        try:
            import subprocess
            cmd = [
                'ffmpeg', '-i', str(file_path), '-f', 'null', '-'
            ]
            result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            
            # Parse duration from ffmpeg output
            duration = None
            for line in result.stderr.split('\n'):
                if 'Duration:' in line:
                    time_str = line.split('Duration: ')[1].split(',')[0].strip()
                    # Parse HH:MM:SS.microseconds
                    time_parts = time_str.split(':')
                    if len(time_parts) == 3:
                        hours = int(time_parts[0])
                        minutes = int(time_parts[1])
                        seconds = float(time_parts[2])
                        duration = hours * 3600 + minutes * 60 + seconds
                    break
            
            return {
                'duration': duration,
                'file_size': file_path.stat().st_size,
                'extension': file_path.suffix.lower()
            }
        except Exception as e:
            logger.warning(f"Could not get media info for {file_path}: {e}")
            return {'duration': None, 'file_size': file_path.stat().st_size, 'extension': file_path.suffix.lower()}

class WhisperTranscriber:
    """Handles transcription using faster-whisper"""
    
    def __init__(self, model_size: str = "large-v3", device: str = "cpu", 
                 compute_type: str = None):
        self.model_size = model_size
        self.device = device
        # Auto-select compute type based on device
        if compute_type is None:
            if device == "cpu":
                self.compute_type = "int8"
            else:
                self.compute_type = "int8_float16"
        else:
            self.compute_type = compute_type
        self.model = None
        
    def load_model(self):
        """Load the Whisper model"""
        try:
            from faster_whisper import WhisperModel
            logger.info(f"Loading {self.model_size} model on {self.device}...")
            self.model = WhisperModel(
                self.model_size, 
                device=self.device, 
                compute_type=self.compute_type
            )
            logger.info("Model loaded successfully")
        except ImportError:
            raise TranscriptionError(
                "faster-whisper not installed. Install with: pip install faster-whisper"
            )
        except Exception as e:
            raise TranscriptionError(f"Failed to load model: {e}")
    
    def transcribe(self, audio_path: Path, temperature: float = 0.0, 
                   beam_size: int = 5, best_of: int = 5, 
                   word_timestamps: bool = True, 
                   without_timestamps: bool = False) -> Dict:
        """Transcribe audio file"""
        if self.model is None:
            self.load_model()
        
        logger.info(f"Transcribing {audio_path.name}...")
        
        # Set random seed for deterministic behavior
        np.random.seed(42)
        
        try:
            segments, info = self.model.transcribe(
                str(audio_path),
                language="en",
                temperature=temperature,
                beam_size=beam_size,
                best_of=best_of,
                word_timestamps=word_timestamps,
                without_timestamps=without_timestamps,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500)
            )
            
            # Convert generator to list for processing
            segments_list = list(segments)
            
            # Process segments
            processed_segments = []
            for segment in segments_list:
                segment_data = {
                    'start': segment.start,
                    'end': segment.end,
                    'text': segment.text.strip(),
                    'words': []
                }
                
                if word_timestamps and hasattr(segment, 'words'):
                    for word in segment.words:
                        segment_data['words'].append({
                            'word': word.word,
                            'start': word.start,
                            'end': word.end,
                            'probability': word.probability
                        })
                
                processed_segments.append(segment_data)
            
            return {
                'segments': processed_segments,
                'language': info.language,
                'language_probability': info.language_probability
            }
            
        except Exception as e:
            raise TranscriptionError(f"Transcription failed: {e}")

class SpeakerDiarizer:
    """Handles speaker diarization using pyannote.audio"""
    
    def __init__(self, max_speakers: int = 5):
        self.max_speakers = max_speakers
        self.pipeline = None
        self.diarization_available = False
        
    def check_availability(self) -> bool:
        """Check if diarization is available"""
        try:
            import os
            if not os.getenv('HUGGINGFACE_TOKEN'):
                logger.info("HUGGINGFACE_TOKEN not set, skipping diarization")
                return False
            
            from pyannote.audio import Pipeline
            self.diarization_available = True
            return True
        except ImportError:
            logger.info("pyannote.audio not available, skipping diarization")
            return False
        except Exception as e:
            logger.warning(f"Diarization check failed: {e}")
            return False
    
    def load_pipeline(self):
        """Load the diarization pipeline"""
        if not self.diarization_available:
            return
        
        try:
            from pyannote.audio import Pipeline
            import os
            
            token = os.getenv('HUGGINGFACE_TOKEN')
            if not token:
                raise TranscriptionError("HUGGINGFACE_TOKEN environment variable not set")
            
            logger.info("Loading speaker diarization pipeline...")
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=token
            )
            logger.info("Diarization pipeline loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load diarization pipeline: {e}")
            self.diarization_available = False
    
    def diarize(self, audio_path: Path) -> List[Dict]:
        """Perform speaker diarization"""
        if not self.diarization_available or self.pipeline is None:
            return []
        
        try:
            logger.info("Performing speaker diarization...")
            diarization = self.pipeline(str(audio_path), num_speakers=self.max_speakers)
            
            # Extract speaker segments
            speaker_segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speaker_segments.append({
                    'start': turn.start,
                    'end': turn.end,
                    'speaker': speaker
                })
            
            logger.info(f"Found {len(speaker_segments)} speaker segments")
            return speaker_segments
            
        except Exception as e:
            logger.warning(f"Diarization failed: {e}")
            return []
    
    def assign_speakers_to_segments(self, segments: List[Dict], 
                                   speaker_segments: List[Dict]) -> List[Dict]:
        """Assign speaker labels to transcription segments"""
        if not speaker_segments:
            return segments
        
        for segment in segments:
            # Find overlapping speaker segments
            segment_start = segment['start']
            segment_end = segment['end']
            
            # Find the speaker with the most overlap
            best_speaker = None
            max_overlap = 0
            
            for speaker_seg in speaker_segments:
                # Calculate overlap
                overlap_start = max(segment_start, speaker_seg['start'])
                overlap_end = min(segment_end, speaker_seg['end'])
                overlap = max(0, overlap_end - overlap_start)
                
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_speaker = speaker_seg['speaker']
            
            segment['speaker'] = best_speaker or 'Unknown'
        
        return segments

class MeetingAnalyzer:
    """Analyzes meeting transcripts for insights"""
    
    def __init__(self):
        self.filler_words = FILLER_WORDS
    
    def analyze(self, segments: List[Dict], duration: Optional[float] = None) -> Dict:
        """Analyze meeting transcript"""
        if not segments:
            return {}
        
        # Basic statistics
        total_segments = len(segments)
        total_text = ' '.join([seg['text'] for seg in segments])
        total_words = len(total_text.split())
        
        # Calculate duration if not provided
        if duration is None and segments:
            duration = segments[-1]['end'] - segments[0]['start']
        
        # Words per minute
        wpm = (total_words / duration * 60) if duration else 0
        
        # Filler word analysis
        filler_counts = self._count_filler_words(total_text.lower())
        total_fillers = sum(filler_counts.values())
        
        # Keyword extraction
        keywords = self._extract_keywords(total_text)
        
        # Speaker analysis (if available)
        speaker_stats = self._analyze_speakers(segments)
        
        # Segment analysis
        segment_lengths = [seg['end'] - seg['start'] for seg in segments]
        avg_segment_length = np.mean(segment_lengths) if segment_lengths else 0
        
        return {
            'summary': {
                'total_duration': duration,
                'total_segments': total_segments,
                'total_words': total_words,
                'words_per_minute': round(wpm, 2),
                'total_filler_words': total_fillers,
                'average_segment_length': round(avg_segment_length, 2)
            },
            'filler_words': filler_counts,
            'keywords': keywords,
            'speaker_analysis': speaker_stats
        }
    
    def _count_filler_words(self, text: str) -> Dict[str, int]:
        """Count occurrences of filler words"""
        counts = {}
        for filler in self.filler_words:
            count = text.count(filler)
            if count > 0:
                counts[filler] = count
        return counts
    
    def _extract_keywords(self, text: str, top_n: int = 20) -> List[Dict]:
        """Extract keywords using basic TF-IDF approach"""
        import re
        from collections import Counter
        
        # Clean text and split into words
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        
        # Remove common stop words
        stop_words = {
            'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of',
            'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those',
            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her',
            'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their'
        }
        
        words = [word for word in words if word not in stop_words]
        
        # Count word frequencies
        word_counts = Counter(words)
        
        # Return top keywords
        top_keywords = word_counts.most_common(top_n)
        return [{'word': word, 'count': count} for word, count in top_keywords]
    
    def _analyze_speakers(self, segments: List[Dict]) -> Dict:
        """Analyze speaker statistics"""
        speaker_stats = {}
        
        for segment in segments:
            speaker = segment.get('speaker', 'Unknown')
            duration = segment['end'] - segment['start']
            word_count = len(segment['text'].split())
            
            if speaker not in speaker_stats:
                speaker_stats[speaker] = {
                    'total_time': 0,
                    'total_words': 0,
                    'segment_count': 0
                }
            
            speaker_stats[speaker]['total_time'] += duration
            speaker_stats[speaker]['total_words'] += word_count
            speaker_stats[speaker]['segment_count'] += 1
        
        # Calculate words per minute for each speaker
        for speaker, stats in speaker_stats.items():
            if stats['total_time'] > 0:
                stats['words_per_minute'] = round(
                    (stats['total_words'] / stats['total_time']) * 60, 2
                )
            else:
                stats['words_per_minute'] = 0
        
        return speaker_stats

class OutputGenerator:
    """Generates various output formats"""
    
    @staticmethod
    def save_txt(segments: List[Dict], output_path: Path, speaker_labels: bool = False):
        """Save as plain text"""
        with open(output_path, 'w', encoding='utf-8') as f:
            for segment in segments:
                if speaker_labels and 'speaker' in segment:
                    f.write(f"[{segment['speaker']}] {segment['text']}\n\n")
                else:
                    f.write(f"{segment['text']}\n\n")
    
    @staticmethod
    def save_srt(segments: List[Dict], output_path: Path, speaker_labels: bool = False):
        """Save as SRT subtitle format"""
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(segments, 1):
                start_time = OutputGenerator._format_timestamp(segment['start'])
                end_time = OutputGenerator._format_timestamp(segment['end'])
                
                if speaker_labels and 'speaker' in segment:
                    text = f"{segment['speaker']}: {segment['text']}"
                else:
                    text = segment['text']
                
                f.write(f"{i}\n{start_time} --> {end_time}\n{text}\n\n")
    
    @staticmethod
    def save_vtt(segments: List[Dict], output_path: Path, speaker_labels: bool = False):
        """Save as WebVTT format"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("WEBVTT\n\n")
            
            for segment in segments:
                start_time = OutputGenerator._format_timestamp(segment['start'], vtt=True)
                end_time = OutputGenerator._format_timestamp(segment['end'], vtt=True)
                
                if speaker_labels and 'speaker' in segment:
                    text = f"{segment['speaker']}: {segment['text']}"
                else:
                    text = segment['text']
                
                f.write(f"{start_time} --> {end_time}\n{text}\n\n")
    
    @staticmethod
    def save_json(segments: List[Dict], output_path: Path, metadata: Dict):
        """Save as JSON with full metadata"""
        output_data = {
            'metadata': metadata,
            'segments': segments
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    @staticmethod
    def _format_timestamp(seconds: float, vtt: bool = False) -> str:
        """Format timestamp for SRT/VTT"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millisecs = int((seconds % 1) * 1000)
        
        if vtt:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millisecs:03d}"
        else:
            return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"

class MeetingTranscriber:
    """Main class for meeting transcription and analysis"""
    
    def __init__(self, model_size: str = "large-v3", device: str = "cpu",
                 max_speakers: int = 5):
        self.model_size = model_size
        self.device = device
        self.max_speakers = max_speakers
        
        # Initialize components
        self.media_processor = MediaProcessor()
        self.transcriber = WhisperTranscriber(model_size, device)
        self.diarizer = SpeakerDiarizer(max_speakers)
        self.analyzer = MeetingAnalyzer()
        
        # Check diarization availability
        self.diarization_enabled = self.diarizer.check_availability()
        if self.diarization_enabled:
            self.diarizer.load_pipeline()
    
    def process_file(self, file_path: Path, output_dir: Path, 
                    formats: List[str], temperature: float = 0.0,
                    beam_size: int = 5, best_of: int = 5,
                    word_timestamps: bool = True) -> bool:
        """Process a single media file"""
        try:
            # Get media info
            media_info = self.media_processor.get_media_info(file_path)
            
            # Transcribe
            transcription_result = self.transcriber.transcribe(
                file_path,
                temperature=temperature,
                beam_size=beam_size,
                best_of=best_of,
                word_timestamps=word_timestamps
            )
            
            segments = transcription_result['segments']
            
            # Perform diarization if enabled
            if self.diarization_enabled:
                speaker_segments = self.diarizer.diarize(file_path)
                segments = self.diarizer.assign_speakers_to_segments(segments, speaker_segments)
            
            # Analyze meeting
            analysis = self.analyzer.analyze(segments, media_info.get('duration'))
            
            # Prepare metadata
            metadata = {
                'filename': file_path.name,
                'file_path': str(file_path),
                'file_size': media_info['file_size'],
                'duration': media_info.get('duration'),
                'model': self.model_size,
                'device': self.device,
                'diarization_enabled': self.diarization_enabled,
                'max_speakers': self.max_speakers,
                'transcription_timestamp': time.time()
            }
            
            # Generate outputs
            base_name = file_path.stem
            self._generate_outputs(base_name, segments, analysis, metadata, 
                                output_dir, formats)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to process {file_path}: {e}")
            return False
    
    def _generate_outputs(self, base_name: str, segments: List[Dict], 
                         analysis: Dict, metadata: Dict, output_dir: Path,
                         formats: List[str]):
        """Generate all requested output formats"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate transcript outputs
        if 'txt' in formats:
            txt_path = output_dir / f"{base_name}.txt"
            OutputGenerator.save_txt(segments, txt_path, self.diarization_enabled)
            logger.info(f"Saved TXT: {txt_path}")
        
        if 'srt' in formats:
            srt_path = output_dir / f"{base_name}.srt"
            OutputGenerator.save_srt(segments, srt_path, self.diarization_enabled)
            logger.info(f"Saved SRT: {srt_path}")
        
        if 'vtt' in formats:
            vtt_path = output_dir / f"{base_name}.vtt"
            OutputGenerator.save_vtt(segments, vtt_path, self.diarization_enabled)
            logger.info(f"Saved VTT: {vtt_path}")
        
        if 'json' in formats:
            json_path = output_dir / f"{base_name}.json"
            OutputGenerator.save_json(segments, json_path, metadata)
            logger.info(f"Saved JSON: {json_path}")
        
        # Generate analysis outputs
        analysis_json_path = output_dir / f"{base_name}_analysis.json"
        with open(analysis_json_path, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved analysis: {analysis_json_path}")
        
        # Generate CSV summary
        analysis_csv_path = output_dir / f"{base_name}_analysis.csv"
        self._save_analysis_csv(analysis, analysis_csv_path)
        logger.info(f"Saved analysis CSV: {analysis_csv_path}")
    
    def _save_analysis_csv(self, analysis: Dict, csv_path: Path):
        """Save analysis summary as CSV"""
        import csv
        
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Write summary
            writer.writerow(['Metric', 'Value'])
            for key, value in analysis['summary'].items():
                writer.writerow([key.replace('_', ' ').title(), value])
            
            # Write filler words
            if analysis['filler_words']:
                writer.writerow([])
                writer.writerow(['Filler Word', 'Count'])
                for word, count in analysis['filler_words'].items():
                    writer.writerow([word, count])
            
            # Write keywords
            if analysis['keywords']:
                writer.writerow([])
                writer.writerow(['Keyword', 'Count'])
                for keyword in analysis['keywords']:
                    writer.writerow([keyword['word'], keyword['count']])
            
            # Write speaker analysis
            if analysis['speaker_analysis']:
                writer.writerow([])
                writer.writerow(['Speaker', 'Total Time (s)', 'Total Words', 'WPM', 'Segments'])
                for speaker, stats in analysis['speaker_analysis'].items():
                    writer.writerow([
                        speaker,
                        round(stats['total_time'], 2),
                        stats['total_words'],
                        stats['words_per_minute'],
                        stats['segment_count']
                    ])

def discover_media_files(path: Path) -> List[Path]:
    """Discover media files in directory"""
    media_files = []
    
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            media_files.append(path)
    elif path.is_dir():
        for ext in SUPPORTED_EXTENSIONS:
            media_files.extend(path.rglob(f"*{ext}"))
    
    return sorted(media_files)

def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Local Meeting Transcription and Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Transcribe a single file
  python transcribe_meeting.py meeting.mov
  
  # Process all media in a directory
  python transcribe_meeting.py /path/to/recordings --batch
  
  # Use specific model and enable diarization
  python transcribe_meeting.py meeting.mov --model large-v3 --diarize --max-speakers 3
  
  # Custom output formats
  python transcribe_meeting.py meeting.mov --formats txt json --output-dir ./results
        """
    )
    
    parser.add_argument('path', type=Path, help='Media file or directory to process')
    parser.add_argument('--output-dir', type=Path, default=Path('./transcripts'),
                       help='Output directory (default: ./transcripts)')
    parser.add_argument('--model', choices=['tiny', 'base', 'small', 'medium', 'large-v3'],
                       default='large-v3', help='Whisper model size (default: large-v3)')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu',
                       help='Device to use (default: cpu)')
    parser.add_argument('--formats', nargs='+', 
                       choices=['txt', 'srt', 'vtt', 'json'],
                       default=['txt', 'srt', 'vtt', 'json'],
                       help='Output formats (default: all)')
    parser.add_argument('--diarize', action='store_true',
                       help='Enable speaker diarization (requires HUGGINGFACE_TOKEN)')
    parser.add_argument('--max-speakers', type=int, default=5,
                       help='Maximum number of speakers for diarization (default: 5)')
    parser.add_argument('--batch', action='store_true',
                       help='Process all media files in directory')
    parser.add_argument('--temperature', type=float, default=0.0,
                       help='Sampling temperature (default: 0.0 for deterministic)')
    parser.add_argument('--beam-size', type=int, default=5,
                       help='Beam search size (default: 5)')
    parser.add_argument('--best-of', type=int, default=5,
                       help='Number of best candidates (default: 5)')
    parser.add_argument('--no-word-timestamps', action='store_true',
                       help='Disable word-level timestamps')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.path.exists():
        console.print(f"[red]Error: Path '{args.path}' does not exist[/red]")
        sys.exit(1)
    
    # Check ffmpeg availability
    media_processor = MediaProcessor()
    if not media_processor.ffmpeg_available:
        console.print("[red]Error: ffmpeg not found![/red]")
        console.print("Install with: brew install ffmpeg")
        sys.exit(1)
    
    # Discover media files
    if args.batch or args.path.is_dir():
        media_files = discover_media_files(args.path)
        if not media_files:
            console.print(f"[yellow]No media files found in {args.path}[/yellow]")
            sys.exit(0)
        console.print(f"Found {len(media_files)} media files to process")
    else:
        media_files = [args.path]
    
    # Initialize transcriber
    try:
        transcriber = MeetingTranscriber(
            model_size=args.model,
            device=args.device,
            max_speakers=args.max_speakers
        )
    except Exception as e:
        console.print(f"[red]Failed to initialize transcriber: {e}[/red]")
        sys.exit(1)
    
    # Process files
    successful = 0
    failed = 0
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        
        for file_path in media_files:
            task = progress.add_task(f"Processing {file_path.name}...", total=None)
            
            try:
                success = transcriber.process_file(
                    file_path,
                    args.output_dir,
                    args.formats,
                    temperature=args.temperature,
                    beam_size=args.beam_size,
                    best_of=args.best_of,
                    word_timestamps=not args.no_word_timestamps
                )
                
                if success:
                    successful += 1
                    progress.update(task, description=f"✓ Completed {file_path.name}")
                else:
                    failed += 1
                    progress.update(task, description=f"✗ Failed {file_path.name}")
                    
            except Exception as e:
                failed += 1
                progress.update(task, description=f"✗ Error {file_path.name}")
                logger.error(f"Error processing {file_path}: {e}")
    
    # Summary
    console.print(f"\n[green]Processing complete![/green]")
    console.print(f"Successful: {successful}, Failed: {failed}")
    
    if successful > 0:
        console.print(f"Outputs saved to: {args.output_dir.absolute()}")
    
    if failed > 0:
        sys.exit(1)

if __name__ == "__main__":
    main()
