import io
import os
import re
import nltk
import pandas as pd
import docx2txt
from datetime import datetime
from dateutil import relativedelta
from . import constants as cs
from pdfminer.converter import TextConverter
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.layout import LAParams
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFSyntaxError
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords


def _extract_pages_from_handle(fh):
    try:
        for page in PDFPage.get_pages(fh, caching=True, check_extractable=True):
            resource_manager = PDFResourceManager()
            fake_file_handle = io.StringIO()
            converter = TextConverter(
                resource_manager, fake_file_handle, codec='utf-8', laparams=LAParams()
            )
            PDFPageInterpreter(resource_manager, converter).process_page(page)
            text = fake_file_handle.getvalue()
            converter.close()
            fake_file_handle.close()
            yield text
    except PDFSyntaxError:
        return


def extract_text_from_pdf(pdf_path):
    if isinstance(pdf_path, io.BytesIO):
        yield from _extract_pages_from_handle(pdf_path)
    else:
        with open(pdf_path, 'rb') as fh:
            yield from _extract_pages_from_handle(fh)


def get_number_of_pages(file_name):
    try:
        if isinstance(file_name, io.BytesIO):
            return sum(1 for _ in PDFPage.get_pages(
                file_name, caching=True, check_extractable=True
            ))
        if isinstance(file_name, str) and file_name.endswith('.pdf'):
            with open(file_name, 'rb') as fh:
                return sum(1 for _ in PDFPage.get_pages(
                    fh, caching=True, check_extractable=True
                ))
        return None
    except PDFSyntaxError:
        return None


def extract_text_from_docx(doc_path):
    try:
        temp = docx2txt.process(doc_path)
        lines = [line.replace('\t', ' ') for line in temp.split('\n') if line]
        return ' '.join(lines)
    except KeyError:
        return ''


def extract_text_from_doc(doc_path):
    return ''


def extract_text(file_path, extension):
    text = ''
    if extension == '.pdf':
        for page in extract_text_from_pdf(file_path):
            text += ' ' + page
    elif extension == '.docx':
        text = extract_text_from_docx(file_path)
    elif extension == '.doc':
        text = extract_text_from_doc(file_path)
    return text


def _parse_sections(text, section_keywords):
    entities = {}
    key = None
    for phrase in (line.strip() for line in text.split('\n')):
        if len(phrase) == 1:
            p_key = phrase
        else:
            p_key = set(phrase.lower().split()) & set(section_keywords)
            try:
                p_key = list(p_key)[0]
            except IndexError:
                p_key = phrase
        if p_key in section_keywords:
            entities[p_key] = []
            key = p_key
        elif key and phrase:
            entities[key].append(phrase)
    return entities


def extract_entity_sections_grad(text):
    return _parse_sections(text, cs.RESUME_SECTIONS_GRAD)


def extract_entity_sections_professional(text):
    return _parse_sections(text, cs.RESUME_SECTIONS_PROFESSIONAL)


def extract_entities_wih_custom_model(custom_nlp_text):
    entities = {}
    for ent in custom_nlp_text.ents:
        entities.setdefault(ent.label_, []).append(ent.text)
    return {label: list(set(values)) for label, values in entities.items()}


def extract_email(text):
    emails = re.findall(r"([^@|\s]+@[^@]+\.[^@|\s]+)", text)
    if emails:
        try:
            return emails[0].split()[0].strip(';')
        except IndexError:
            return None
    return None


def extract_name(nlp_text=None, matcher=None, text=None):
    if nlp_text is not None and matcher is not None:
        pattern = [cs.NAME_PATTERN]
        matcher.add('NAME', None, *pattern)
        matches = matcher(nlp_text)
        for _, start, end in matches:
            span = nlp_text[start:end]
            if 'name' not in span.text.lower():
                return span.text

    if text:
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
            words = line.split()
            if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w):
                return ' '.join(words)
        for line in text.split('\n'):
            line = line.strip()
            if line:
                return line

    return None


def _normalize_phone_digits(digits):
    digits = re.sub(r'\D', '', digits)
    if digits.startswith('91') and len(digits) >= 12:
        digits = digits[2:]
    if digits.startswith('0'):
        digits = digits.lstrip('0')
    if len(digits) > 10:
        digits = digits[-10:]
    return digits


def extract_mobile_number(text, custom_regex=None):
    default_regex = r'(\d{3}[-\.\s]??\d{3}[-\.\s]??\d{4}|\(\d{3}\)[-\.\s]*\d{3}[-\.\s]??\d{4}|\d{3}[-\.\s]??\d{4})'
    pattern = custom_regex if custom_regex else default_regex
    matches = re.findall(re.compile(pattern), text)

    if matches:
        digits = _normalize_phone_digits(''.join(matches[0]))
        if len(digits) == 10:
            return digits

    all_digits = re.sub(r'\D', '', text)
    normalised = _normalize_phone_digits(all_digits)
    if len(normalised) >= 10:
        return normalised[:10]

    return None


def extract_skills(nlp_text, noun_chunks, skills_file=None):
    csv_path = skills_file or os.path.join(os.path.dirname(__file__), 'skills.csv')
    skills = set(pd.read_csv(csv_path).columns.str.lower())
    tokens = [token.text for token in nlp_text if not token.is_stop]

    skillset = set()
    for token in tokens:
        if token.lower() in skills:
            skillset.add(token.lower())
    for chunk in noun_chunks:
        chunk_text = chunk.text.lower().strip()
        if chunk_text in skills:
            skillset.add(chunk_text)

    return [s.capitalize() for s in sorted(skillset)]


def extract_skills_from_text(text, skills_file=None):
    csv_path = skills_file or os.path.join(os.path.dirname(__file__), 'skills.csv')
    skills = set(pd.read_csv(csv_path).columns.str.lower())

    tokens = [
        t.strip(',.()[]:;"\'').lower()
        for t in text.split()
        if t.strip(',.()[]:;"\'')
    ]
    matched = {token for token in tokens if token in skills}
    return [s.capitalize() for s in sorted(matched)]


def extract_education(nlp_text):
    edu = {}
    try:
        for index, text in enumerate(nlp_text):
            for token in text.split():
                token = re.sub(r'[?$.|!,]', '', token)
                if token.upper() in cs.EDUCATION and token not in cs.STOPWORDS:
                    edu[token] = text + nlp_text[index + 1]
    except IndexError:
        pass

    education = []
    for key, context in edu.items():
        year_match = re.search(re.compile(cs.YEAR), context)
        education.append((key, year_match.group(0)) if year_match else key)
    return education


def extract_college_degree_from_text(text):
    college = None
    degree = None

    lines = [l.strip() for l in text.split('\n') if l.strip()]
    lower_lines = [l.lower() for l in lines]

    edu_start = next(
        (idx + 1 for idx, line in enumerate(lower_lines)
         if any(kw in line for kw in ['education', 'qualification', 'academics', 'academic'])),
        None
    )

    if edu_start is not None:
        all_sections = cs.RESUME_SECTIONS_PROFESSIONAL + cs.RESUME_SECTIONS_GRAD
        edu_block = []
        for line in lines[edu_start:]:
            if any(sec in line.lower() for sec in all_sections):
                break
            edu_block.append(line)
    else:
        edu_block = lines

    college_pattern = re.compile(
        r'\b(university|college|institute|school|academy|polytechnic|campus)\b',
        flags=re.I
    )
    degree_aliases = [
        'bachelor', 'master', r'b\.tech', r'm\.tech', 'btech', 'mtech',
        r'b\.e', r'm\.e', r'b\.s', r'm\.s', r'b\.a', r'm\.a',
        'mba', 'mca', 'msc', 'bsc', 'phd', 'doctorate', 'diploma', 'certificate'
    ]

    def _find_degree(line_text):
        for deg in cs.EDUCATION:
            if re.search(r'\b' + re.escape(deg) + r'\b', line_text, flags=re.I):
                return deg.upper()
        for alias in degree_aliases:
            if re.search(r'\b' + alias + r'\b', line_text, flags=re.I):
                return alias.replace('\\.', '').upper()
        return None

    for line in edu_block:
        if not college and college_pattern.search(line):
            college = line
        if not degree:
            degree = _find_degree(line)
        if college and degree:
            break

    if not college or not degree:
        for line in lines:
            if not college and college_pattern.search(line):
                college = line
            if not degree:
                degree = _find_degree(line)
            if college and degree:
                break

    return college, degree


def get_number_of_months_from_dates(date1, date2):
    if date2.lower() == 'present':
        date2 = datetime.now().strftime('%b %Y')

    def _truncate_month(date_str):
        parts = date_str.split()
        if parts and len(parts[0]) > 3:
            return parts[0][:3] + ' ' + parts[1]
        return date_str

    try:
        date1 = _truncate_month(date1)
        date2 = _truncate_month(date2)
    except IndexError:
        return 0

    try:
        d1 = datetime.strptime(date1, '%b %Y')
        d2 = datetime.strptime(date2, '%b %Y')
        delta = relativedelta.relativedelta(d2, d1)
        return delta.years * 12 + delta.months
    except ValueError:
        return 0


def get_total_experience(experience_list):
    date_range_pattern = re.compile(
        r'(?P<fmonth>\w+.\d+)\s*(\D|to)\s*(?P<smonth>\w+.\d+|present)',
        re.I
    )
    months = 0
    for line in experience_list:
        match = date_range_pattern.search(line)
        if match:
            months += get_number_of_months_from_dates(
                match.group('fmonth'), match.group('smonth')
            )
    return months


def extract_experience(resume_text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    tokens = nltk.word_tokenize(resume_text)
    filtered = [
        w for w in tokens
        if w not in stop_words and lemmatizer.lemmatize(w) not in stop_words
    ]

    tagged = nltk.pos_tag(filtered)
    chunked = nltk.RegexpParser('P: {<NNP>+}').parse(tagged)

    phrases = [
        ' '.join(word for word, _ in subtree.leaves())
        for subtree in chunked.subtrees(filter=lambda x: x.label() == 'P')
        if len(subtree.leaves()) >= 2
    ]

    return [
        phrase[phrase.lower().index('experience') + 10:]
        for phrase in phrases
        if 'experience' in phrase.lower()
    ]


def extract_current_designation(experience_list):
    if not experience_list or not isinstance(experience_list, list):
        return None

    present_idx = next(
        (idx for idx, line in enumerate(experience_list)
         if isinstance(line, str) and 'present' in line.lower()),
        None
    )
    if present_idx is None:
        return None

    location_pattern = re.compile(
        r'\b(pune|india|mumbai|hyderabad|bangalore|karnataka|california|new york|usa)\b',
        flags=re.I
    )

    for back in range(1, 5):
        idx = present_idx - back
        if idx < 0:
            break
        line = experience_list[idx].strip()
        if not line:
            continue
        if re.search(r'\d{4}|present', line, flags=re.I):
            continue
        if location_pattern.search(line):
            continue
        if len(line.split()) <= 8:
            return line

    return None


def extract_companies_from_experience(experience_list):
    if not experience_list:
        return None

    role_terms = {
        'intern', 'developer', 'engineer', 'consultant', 'manager',
        'analyst', 'director', 'lead', 'principal', 'architect',
        'specialist', 'coordinator', 'internship', 'data', 'designer',
        'qa', 'test', 'technical', 'devops', 'writer', 'full stack'
    }
    action_words = re.compile(
        r'\b(accomplished|responsible|built|implemented|managed|created|units|months|year|experience|projects)\b',
        flags=re.I
    )
    date_pattern = re.compile(
        r'\b(january|february|march|april|may|june|july|august|'
        r'september|october|november|december|present|\d{4})\b',
        flags=re.I
    )
    location_pattern = re.compile(
        r'\b(pune|india|mumbai|hyderabad|bangalore|karnataka|california|new york|usa)\b',
        flags=re.I
    )

    companies = []
    for entry in experience_list:
        if not isinstance(entry, str):
            continue
        line = entry.strip()
        if not line:
            continue
        if date_pattern.search(line):
            continue
        if location_pattern.search(line):
            continue
        if action_words.search(line):
            continue
        if len(line) > 45:
            continue
        if line[0] in ('•', '*', '-') or '•' in line:
            continue
        if re.search(r'\d', line) and not line.replace(' ', '').isalpha():
            continue
        if any(term in line.lower() for term in role_terms):
            continue
        if any(c.isalpha() for c in line):
            companies.append(line)

    seen = set()
    result = []
    for company in companies:
        if company not in seen:
            seen.add(company)
            result.append(company)

    return result or None


def cleanup(token, lower=True):
    return token.lower().strip() if lower else token.strip()