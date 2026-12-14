"""Read the question and response window from an Ego-TimeQA conversation."""

def parse_sample(d):
    clip = query = qturn = rturn = answer = None
    nturns = 0
    cur = None
    standby = []
    for m in d["messages"]:
        if m["role"] == "user" and isinstance(m["content"], list):
            vids = [c for c in m["content"] if c.get("type") == "video_url"]
            if vids:
                clip = vids[0]["video_url"]["url"]
                cur = int(vids[0]["video_metadata"]["clip_start_time"])
                nturns = max(nturns, cur + 1)
                for c in m["content"]:
                    if c.get("type") == "text":
                        txt = c["text"].replace("<VIDEO_CONTEXT>", "").replace("<PROBE_CONTEXT>", "").strip()
                        if txt:
                            query, qturn = txt, cur
        elif m["role"] == "assistant" and isinstance(m["content"], str):
            if m["content"].startswith("</Standby>"):
                standby.append(cur)
            elif m["content"].startswith("</Response>"):
                rturn = cur
                answer = m["content"][len("</Response>"):].strip()
    return dict(id=int(d["id"]), clip=clip, query=query, qturn=qturn, rturn=rturn,
                nturns=nturns, standby=standby, answer=answer)



def scorable(event):
    return (event["query"] is not None and event["qturn"] is not None
            and event["rturn"] is not None and event["qturn"] <= event["rturn"])
