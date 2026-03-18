import json
from pyresparser import ResumeParser

parser = ResumeParser('OmkarResume.pdf')
result = parser.get_extracted_data()
print(result)
with open('pyresparser_output.json', 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print('Saved output to pyresparser_output.json')
