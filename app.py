import streamlit as st
import pandas as pd
import google.generativeai as genai

# --- PAGE CONFIG ---
st.set_page_config(page_title="LinkedIn X-Ray Builder", layout="centered")
st.title("LinkedIn X-Ray Boolean Builder")

# --- API KEY SETUP ---
api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.warning("Please configure your Gemini API Key in Streamlit Secrets.")
    st.stop()
genai.configure(api_key=api_key)

# --- LOAD DATA (Isolating Location Load) ---
@st.cache_data
def load_names_data():
    try: return pd.read_csv('names.csv')
    except FileNotFoundError: return None

@st.cache_data
def load_location_data():
    try: return pd.read_csv('location_data.csv')
    except FileNotFoundError: return None

# --- HELPER FUNCTIONS ---
def get_name_variants(first_name, df):
    if df is None or first_name == "": return [first_name]
    matches = df[(df['name1'].str.lower() == first_name.lower()) | 
                 (df['name2'].str.lower() == first_name.lower())]
    
    variants = set([first_name])
    for _, row in matches.iterrows():
        variants.add(row['name1'])
        variants.add(row['name2'])
    return list(variants)

def get_location_or_block(location, df):
    if df is None or not location: return ""
    city_search = location.split(',')[0].strip()
    match = df[df['City'].str.contains(city_search, case=False, na=False)]
    
    cities_to_include = [city_search]
    if not match.empty:
        nearby_raw = match.iloc[0].get('Nearby Cities', '')
        if pd.notna(nearby_raw) and nearby_raw:
            nearby_list = [c.strip() for c in str(nearby_raw).split(',')]
            cities_to_include.extend(nearby_list)
            
    unique_cities = list(set(cities_to_include))
    quoted_cities = [f'"{c}"' if ' ' in c else c for c in unique_cities]
    return f"({' OR '.join(quoted_cities)})"

# --- UI INPUTS ---
with st.form("candidate_form"):
    first_name = st.text_input("First Name (Required)*")
    last_name = st.text_input("Last Name (Required)*")
    title = st.text_input("Job Title")
    company = st.text_input("Company")
    location = st.text_input("Location (e.g., Dallas, TX)")
    
    st.markdown("---")
    use_fallback = st.checkbox("Searches failed? Check here to run the Geo-Industry Fallback search.")
    
    submitted = st.form_submit_button("Generate X-Ray Strings")

# --- EXECUTION LOGIC ---
if submitted:
    if not first_name or not last_name:
        st.error("First and Last name are required.")
    else:
        with st.spinner("Building optimized strings..."):
            names_df = load_names_data()
            variants = get_name_variants(first_name, names_df)
            variants_str = ", ".join(variants)
            
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            if not use_fallback:
                # PATH A: Standard Search (Ignores Location DB)
                system_prompt = f"""
                You are an expert technical sourcing assistant. Build optimized LinkedIn X-Ray boolean search strings.
                
                CANDIDATE DATA:
                - Target Name: {first_name} {last_name}
                - Exact Name Variants Found in DB: {variants_str}
                - Title: {title}
                - Company: {company}
                
                RULES:
                1. NAME BLOCK: Create an `intitle:()` block. If multiple variants, use an OR statement. If one, use quotes.
                2. TITLE BLOCK: Expand abbreviations (e.g., PM -> Project Manager). Strip seniority.
                3. COMPANY BLOCK: Quote multi-word companies. Strip LLC/Inc. Unquoted for single distinct words.
                4. TWO STRING OUTPUT: 
                   - Primary String: (Name Block) (Title Block) (Company Block).
                   - Bubble-Up String: All Title and Company elements combined into a single OR group.
                
                OUTPUT FORMAT:
                **1. Primary String (Strict):**
                `[String Here]`
                
                **2. Bubble-Up String (Broad):**
                `[String Here]`
                """
                response = model.generate_content(system_prompt)
                st.success("Standard Strings Generated!")
                st.markdown(response.text)
                
            else:
                # PATH B: Fallback Search (Consults Location DB)
                location_df = load_location_data()
                location_or_block = get_location_or_block(location, location_df)
                
                system_prompt = f"""
                You are an expert technical sourcing assistant. Build a highly broad fallback LinkedIn X-Ray boolean search string.
                
                CANDIDATE DATA:
                - Target Name: {first_name} {last_name}
                - Exact Name Variants Found in DB: {variants_str}
                - Location OR Block: {location_or_block}
                
                RULES:
                1. NAME BLOCK: Create an `intitle:()` block. If multiple variants, use an OR statement. If one, use quotes.
                2. FALLBACK STRING OUTPUT: The Name block remains constant. Ignore Title and Company entirely. Append this exact block: `("access control" OR "electronic security" OR "ESS" OR "security systems" OR "security system" OR "PACS" OR "physical security" OR "low voltage" OR "system integration" OR "systems integration")`. Finally, append the provided Location OR Block.
                
                OUTPUT FORMAT:
                **3. Geo-Industry String (Fallback):**
                `[String Here]`
                
                **Rationale:**
                [Brief explanation noting that title/company were dropped in favor of industry keywords and location.]
                """
                response = model.generate_content(system_prompt)
                st.success("Fallback String Generated!")
                st.markdown(response.text)
