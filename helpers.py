# helpers.py
import json

def _parse_strings_list(value):
    """
    Parse stop sequences from widget string.
    Accepts:
      - JSON list with double quotes: '["a","b"]'
      - JSON-like with single quotes:  "['a','b']"
      - Comma-separated:               'a,b' or '"a","b"' or "'a','b'"
    Returns list of clean strings (empty list if no value).
    """
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip().strip('\'"') for x in value if str(x).strip()]
        
    s = str(value).strip()
    if not s:
        return []
    
    # Попытка 1: Валидный JSON с двойными кавычками
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip().strip('\'"') for x in parsed if str(x).strip()]
            return [str(parsed).strip().strip('\'"')]
        except Exception:
            pass
            
        # Попытка 2: JSON-подобный с одинарными кавычками ['a','b']
        try:
            fixed = s.replace("'", '"')
            parsed = json.loads(fixed)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
            
        # Попытка 3: Убираем внешние скобки и парсим как CSV
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1].strip()
            if not s:
                return []
    
    # Fallback: CSV с очисткой от кавычек и пробелов
    return [x.strip().strip('\'"') for x in s.split(",") if x.strip().strip('\'"')]

def _parse_float_list(value):
    """
    Parse tensor_split-like list.
    Accepts: '[0.7,0.3]' or '0.7,0.3'
    """
    if value is None:
        return []
    if isinstance(value, list):
        try:
            return [float(x) for x in value]
        except (ValueError, TypeError):
            return []
            
    s = str(value).strip()
    if not s:
        return []
        
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [float(x) for x in parsed]
        except Exception:
            pass
            
        # Убираем внешние скобки
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1].strip()
            if not s:
                return []
    
    # CSV
    try:
        return [float(x.strip()) for x in s.split(",") if x.strip()]
    except (ValueError, TypeError):
        return []