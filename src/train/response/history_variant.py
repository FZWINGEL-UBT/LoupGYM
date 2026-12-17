"""Apply a bound and the device history sampler to the same generated tree."""
import os
if os.environ['VARIANT']=='bound':
    import bound
elif os.environ['VARIANT']=='lower':
    import lower
else:
    raise ValueError('unknown variant')
import trace
