# Error Code Reference

## ERR-4012: Upload too large
A single file is larger than the 50 GB limit. Split the file, or use the command line tool, which uploads large files in parts.

## ERR-4021: Sync conflict
The same file was changed on two devices at once. Both versions are kept. The older one gets the word "conflict" in its name. Compare them and delete the one you do not need.

## ERR-5003: Storage node unavailable
A storage server is temporarily down. Your data is safe because three copies are kept in separate buildings. The app retries by itself. Contact support if this lasts longer than 15 minutes.

## ERR-4290: Too many requests
Your program sent more than 100 API calls in a minute. Wait for the number of seconds given in the Retry-After header, then continue.

## ERR-4031: Region blocked
Your administrator has limited access to certain countries. Ask them to add your location under Admin > Access rules.
