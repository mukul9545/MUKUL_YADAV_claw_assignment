import os
import multiprocessing as mp
import io
import pprint

try:
    import spacy
    from spacy.matcher import Matcher
    SPACY_AVAILABLE = True
except ImportError:
    spacy = None
    Matcher = None
    SPACY_AVAILABLE = False

from . import utils


class ResumeParser(object):

    def __init__(self, resume, skills_file=None, custom_regex=None):
        self.__resume       = resume
        self.__skills_file  = skills_file
        self.__custom_regex = custom_regex

        self.__details = {
            'name':             None,
            'email':            None,
            'mobile_number':    None,
            'skills':           None,
            'college_name':     None,
            'degree':           None,
            'designation':      None,
            'experience':       None,
            'company_names':    None,
            'no_of_pages':      None,
            'total_experience': None,
        }

        if not isinstance(self.__resume, io.BytesIO):
            ext = os.path.splitext(self.__resume)[1].split('.')[1]
        else:
            ext = self.__resume.name.split('.')[1]

        self.__text_raw = utils.extract_text(self.__resume, '.' + ext)
        self.__text     = ' '.join(self.__text_raw.split())

        self.__nlp         = None
        self.__custom_nlp  = None
        self.__matcher     = None
        self.__noun_chunks = []

        if SPACY_AVAILABLE:
            self.__load_spacy_models()

        self.__get_basic_details()

    def get_extracted_data(self):
        return self.__details

    def __load_spacy_models(self):
        try:
            nlp        = spacy.load('en_core_web_sm')
            custom_nlp = spacy.load(os.path.dirname(os.path.abspath(__file__)))
            self.__matcher     = Matcher(nlp.vocab)
            self.__nlp         = nlp(self.__text)
            self.__custom_nlp  = custom_nlp(self.__text_raw)
            self.__noun_chunks = list(self.__nlp.noun_chunks)
        except Exception:
            pass

    def __extract_with_spacy(self):
        cust_ent = utils.extract_entities_wih_custom_model(self.__custom_nlp)
        name     = utils.extract_name(self.__nlp, matcher=self.__matcher)
        skills   = utils.extract_skills(
            self.__nlp, self.__noun_chunks, self.__skills_file
        )
        return cust_ent, name, skills

    def __extract_without_spacy(self):
        cust_ent = {}
        name     = utils.extract_name(text=self.__text_raw)
        skills   = utils.extract_skills_from_text(self.__text, self.__skills_file)
        return cust_ent, name, skills

    def __get_basic_details(self):
        spacy_ready = self.__nlp is not None and self.__custom_nlp is not None
        if spacy_ready:
            cust_ent, name, skills = self.__extract_with_spacy()
        else:
            cust_ent, name, skills = self.__extract_without_spacy()

        email    = utils.extract_email(self.__text)
        mobile   = utils.extract_mobile_number(self.__text, self.__custom_regex)
        entities = utils.extract_entity_sections_grad(self.__text_raw)

        try:
            self.__details['name'] = cust_ent['Name'][0]
        except (IndexError, KeyError):
            self.__details['name'] = name

        self.__details['email']         = email
        self.__details['mobile_number'] = mobile
        self.__details['skills']        = skills
        self.__details['college_name']  = entities.get('College Name')
        self.__details['degree']        = cust_ent.get('Degree')
        self.__details['designation']   = cust_ent.get('Designation')
        self.__details['company_names'] = cust_ent.get('Companies worked at')

        experience_lines = entities.get('experience', [])
        self.__details['experience']       = experience_lines
        self.__details['total_experience'] = (
            round(utils.get_total_experience(experience_lines) / 12, 2)
            if experience_lines else 0
        )

        self.__apply_fallbacks()
        self.__details['no_of_pages'] = utils.get_number_of_pages(self.__resume)

    def __apply_fallbacks(self):
        experience = self.__details.get('experience') or []

        if not self.__details['company_names'] and experience:
            self.__details['company_names'] = (
                utils.extract_companies_from_experience(experience) or None
            )

        if not self.__details['designation'] and experience:
            self.__details['designation'] = (
                utils.extract_current_designation(experience) or None
            )

        if not self.__details['college_name'] or not self.__details['degree']:
            college, degree = utils.extract_college_degree_from_text(self.__text_raw)
            if college and not self.__details['college_name']:
                self.__details['college_name'] = college
            if degree and not self.__details['degree']:
                self.__details['degree'] = degree


def resume_result_wrapper(resume):
    return ResumeParser(resume).get_extracted_data()


if __name__ == '__main__':
    pool    = mp.Pool(mp.cpu_count())
    resumes = [
        os.path.join(root, filename)
        for root, _, filenames in os.walk('resumes/')
        for filename in filenames
    ]

    results = [pool.apply_async(resume_result_wrapper, args=(r,)) for r in resumes]
    results = [p.get() for p in results]

    pprint.pprint(results)