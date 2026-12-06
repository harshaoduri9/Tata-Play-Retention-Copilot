"""Retrying client for the supplied offline completion mock or an opt-in live endpoint."""
import os,time
import mock_llm
BASE_DELAY=0.05

class LLMError(RuntimeError):
    """Raised when a completion endpoint returns a non-retryable error."""

def call_llm(messages,temperature=0.0,max_tokens=300):
    """Send chat messages, retry 429 responses at most three times, and return completion text."""
    mode=os.getenv('LLM_MODE','mock').lower(); live=mode=='live'
    url=os.getenv('LLM_URL','https://openrouter.ai/api/v1/chat/completions') if live else mock_llm.URL
    headers={'Content-Type':'application/json'}
    headers['Authorization']='Bearer '+(os.getenv('LLM_API_KEY','offline-token') if live else 'offline-token')
    payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
    for attempt in range(4):
        if live:
            import requests
            response=requests.post(url,headers=headers,json=payload,timeout=60)
        else:
            response=mock_llm.post(url,headers=headers,json=payload)
        if response.status_code==429:
            if attempt>=3: raise LLMError('Completion endpoint remained rate limited after 3 retries.')
            time.sleep(BASE_DELAY*(2**attempt)); continue
        if response.status_code!=200:
            raise LLMError(f'Completion endpoint returned HTTP {response.status_code}: {response.text}')
        body=response.json(); choice=body['choices'][0]
        if choice.get('finish_reason')=='length':
            print('Warning: completion hit max_tokens (finish_reason=length).')
        return choice['message']['content']
    raise LLMError('Completion failed after retry limit.')

def count_rate_limit_responses(messages_list):
    """Run requests and return total mock calls and recovered 429 responses for a reset mock."""
    before=mock_llm._state['calls']; recovered=0
    for messages in messages_list:
        old=mock_llm._state['calls']; call_llm(messages); recovered+=mock_llm._state['calls']-old-1
    return mock_llm._state['calls']-before,recovered
