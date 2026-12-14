"""One-call constrained format for the T-series observation contract."""
from __future__ import annotations

import torch
from transformers import LogitsProcessor


class SSRGrammar(LogitsProcessor):
    """Force separators while leaving semantic spans and choices model-generated."""
    handles_modality = True

    def __init__(self, tokenizer, prompt_length):
        self.prompt_length = prompt_length
        self.encode = lambda s: tuple(tokenizer.encode(s, add_special_tokens=False))
        self.native = {s: self.encode(s) for s in ('</Response>', '</Standby>', '</Silence>')}
        self.mod = {s: self.encode(s + '</mod>') for s in ('rgb', 'depth', 'rgb+depth')}
        self.forced = {s: self.encode(s) for s in ('\nOBS: action=', '; state=',
                                                   '\nANSWER: ', '\n<mod>')}
        self.eos = tokenizer.eos_token_id
        self.special = set(tokenizer.all_special_ids)
        self.unsafe_free = self.special | {index for token,index in tokenizer.get_vocab().items()
                                           if '<' in token or '>' in token}
        if any(not tokens for mapping in (self.native,self.mod,self.forced)
               for tokens in mapping.values()):
            raise ValueError('empty SSR grammar tokenization')

    def _stages(self, native):
        stages = [('choice', self.native), ('forced', self.forced['\nOBS: action=']),
                  ('free_until', (self.forced['; state='], 16))]
        if native == '</Response>':
            stages += [('free_until', (self.forced['\nANSWER: '], 16)),
                       ('free_until', (self.forced['\n<mod>'], 16))]
        else:
            stages += [('free_until', (self.forced['\n<mod>'], 16))]
        stages += [('choice', self.mod),
                   ('eos', self.eos)]
        return stages

    def _next(self, generated):
        position, native = 0, None
        for kind, value in self._stages(None):
            # Once the native choice is known, rebuild the remaining stages.
            if native is not None:
                break
            if kind != 'choice':
                raise AssertionError('native decision must be first')
            suffix = tuple(generated[position:])
            candidates = [(name, tokens) for name,tokens in value.items()
                          if tokens[:len(suffix)] == suffix]
            complete = [(name,tokens) for name,tokens in value.items()
                        if len(suffix) >= len(tokens) and suffix[:len(tokens)] == tokens]
            if complete:
                native = complete[0][0]
                position += len(complete[0][1])
                break
            if candidates:
                return {tokens[len(suffix)] for _,tokens in candidates}
            raise ValueError('invalid native decision prefix')
        for kind,value in self._stages(native)[1:]:
            suffix = tuple(generated[position:])
            if kind == 'forced':
                consumed = min(len(suffix), len(value))
                if suffix[:consumed] != value[:consumed]:
                    raise ValueError('invalid forced SSR separator')
                if consumed < len(value):
                    return {value[consumed]}
                position += len(value)
            elif kind == 'free_until':
                terminator, cap = value
                located = next((j for j in range(len(suffix)-len(terminator)+1)
                                if suffix[j:j+len(terminator)] == terminator), None)
                if located is not None:
                    position += located + len(terminator)
                else:
                    partial = max((n for n in range(1, min(len(suffix), len(terminator)-1)+1)
                                   if tuple(suffix[-n:]) == terminator[:n]), default=0)
                    if partial:
                        return {terminator[partial]}
                    if len(suffix) < cap:
                        return None
                    return {terminator[0]}
            elif kind == 'choice':
                candidates = [(name,tokens) for name,tokens in value.items()
                              if tokens[:len(suffix)] == suffix]
                complete = [(name,tokens) for name,tokens in value.items()
                            if len(suffix) >= len(tokens) and suffix[:len(tokens)] == tokens]
                if complete:
                    position += len(complete[0][1])
                elif candidates:
                    return {tokens[len(suffix)] for _,tokens in candidates}
                else:
                    raise ValueError('invalid SSR choice prefix')
            elif kind == 'eos':
                return {value}
        return {self.eos}

    def __call__(self, input_ids, scores):
        output = scores.clone()
        for row in range(len(input_ids)):
            allowed = self._next(input_ids[row, self.prompt_length:].tolist())
            if allowed is None:
                output[row, list(self.unsafe_free)] = float('-inf')
            else:
                output[row].fill_(float('-inf'))
                output[row, list(allowed)] = scores[row, list(allowed)]
        return output
