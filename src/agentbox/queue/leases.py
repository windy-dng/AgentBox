"""Small atomic scripts for a single dedicated Redis 7 instance.

All operations take stream and task as KEYS[1:2]. ARGV[1:3] are group,
consumer and entry. Redis executes each script without interleaved claims.
No model or client code is interpolated into Lua.
"""

_PENDING = """
local pel = redis.call('XPENDING', KEYS[1], ARGV[1], ARGV[3], ARGV[3], 1)
if #pel == 0 or pel[1][2] ~= ARGV[2] then return 0 end
"""

BEGIN = (
    _PENDING
    + """
local state = redis.call('HGET', KEYS[2], 'status')
if state ~= 'queued' and state ~= 'running' then
    redis.call('XACK', KEYS[1], ARGV[1], ARGV[3])
    redis.call('XDEL', KEYS[1], ARGV[3])
    return 0
end
local attempt = redis.call('HINCRBY', KEYS[2], 'attempts', 1)
redis.call('HSETNX', KEYS[2], 'started_at', ARGV[4])
redis.call('HSET', KEYS[2], 'owner', ARGV[2], 'status', 'running')
redis.call('XADD', KEYS[3], 'MAXLEN', ARGV[5], '*', 'type', 'running',
           'data', '{"attempt":' .. attempt .. '}')
return redis.call('HGETALL', KEYS[2])
"""
)

_OWNED = (
    _PENDING
    + """
local task = redis.call('HMGET', KEYS[2], 'owner', 'attempts', 'status')
if task[1] ~= ARGV[2] or task[2] ~= ARGV[4] or task[3] ~= 'running' then return 0 end
"""
)

RENEW = (
    _OWNED
    + """
redis.call('XCLAIM', KEYS[1], ARGV[1], ARGV[2], 0, ARGV[3], 'JUSTID')
return 1
"""
)

SAVE = (
    _OWNED
    + """
redis.call('SET', KEYS[3], ARGV[5])
return 1
"""
)

EMIT = (
    _OWNED
    + """
redis.call('XADD', KEYS[3], 'MAXLEN', ARGV[5], '*', 'type', ARGV[6], 'data', ARGV[7])
return 1
"""
)

# KEYS[3:5] are the events, checkpoint, and dead-letter stream.
FINISH = (
    _OWNED
    + """
redis.call('HSET', KEYS[2], 'status', ARGV[5], 'result', ARGV[6],
           'usage', ARGV[7], 'finished_at', ARGV[8])
redis.call('HDEL', KEYS[2], 'owner')
if ARGV[5] == 'dead' then
    redis.call('XADD', KEYS[5], 'MAXLEN', ARGV[9], '*', 'task_id', ARGV[10], 'error', ARGV[11])
end
redis.call('XADD', KEYS[3], 'MAXLEN', ARGV[12], '*', 'type', 'done', 'data', ARGV[13])
redis.call('EXPIRE', KEYS[2], ARGV[14])
redis.call('EXPIRE', KEYS[3], ARGV[14])
redis.call('DEL', KEYS[4])
redis.call('XACK', KEYS[1], ARGV[1], ARGV[3])
redis.call('XDEL', KEYS[1], ARGV[3])
return 1
"""
)
