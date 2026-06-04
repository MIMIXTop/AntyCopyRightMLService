import json
import cProfile
import pstats

from RequestModels.requests import DocumentRequest
from TextAnalysis.text_operations import analyze_documents

with open("sample_request.json", "r", encoding="utf-8") as f:
    raw = json.load(f)

documents = [DocumentRequest.model_validate(item) for item in raw]

profiler = cProfile.Profile()
profiler.enable()

result = analyze_documents(documents)

profiler.disable()
profiler.dump_stats("profile.prof")

stats = pstats.Stats(profiler)
stats.sort_stats("cumtime").print_stats(30)