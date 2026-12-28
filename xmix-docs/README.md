# xmix-docs on manual_hooks: built against an outdated xMIx

Everything in this folder was written while porting xMIx from the old
reference, `~/xMIx` at a129222 (2026-08-06). The xMIx author has since said
that repo is outdated. The reference is now
[mishaster/vLLM_Patched](https://github.com/mishaster/vLLM_Patched), cloned
at `~/xMIx_v2`.

Keep these files as the record of the first port (steps 1 to 4b). Don't use
them as a description of xMIx:

- The slot table, the design page and the list of xMIx ops and conditions
  describe the old repo.
- The parity checks compare against the old repo's classes.
- The deliberate differences from xMIx listed in the step plans are
  differences from the old repo.

The hook ports restart from scratch on branch `hooks_v2`, against `~/xMIx_v2`,
one hook at a time.
