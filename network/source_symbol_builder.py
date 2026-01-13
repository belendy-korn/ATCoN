import logging

from .TRN import TRN_base, TRN_fcbn, TRN_cls
from .config import get_config
from .dsbn import convert_bn_to_dsbn

def get_source_symbol(name, print_net=False, segments=5, consensus_type='avg', fcbn_type='ori', classifier_type='ori', batch_size=16, **kwargs):

	logging.info("Network:: Getting symbol using {} network.".format(name))

	use_dsbn = bool(kwargs.pop('use_dsbn', False))
	dsbn_domains = int(kwargs.pop('dsbn_domains', 2))

	if name.upper() == 'TRN':
		logging.info("Network:: For frame-based method using {} segments".format(segments))
		net_feat = TRN_base(segments=segments, consensus_type=consensus_type, **kwargs)
		net_fc = TRN_fcbn(consensus_type=consensus_type, fcbn_type=fcbn_type, **kwargs)
		net_cls = TRN_cls(consensus_type=consensus_type, classifier_type=classifier_type, **kwargs)
	else:
		logging.error("network '{}'' not implemented".format(name))
		raise NotImplementedError()

	if use_dsbn:
		logging.info("Network:: Converting BN to DSBN (domains={})".format(dsbn_domains))
		net_feat = convert_bn_to_dsbn(net_feat, num_domains=dsbn_domains, inplace=True)
		net_fc = convert_bn_to_dsbn(net_fc, num_domains=dsbn_domains, inplace=True)
		net_cls = convert_bn_to_dsbn(net_cls, num_domains=dsbn_domains, inplace=True)

	if print_net:
		logging.debug("Symbol:: Network Architecture:")
		logging.debug(net)

	input_conf = get_config(name, **kwargs)
	return net_feat, net_fc, net_cls, input_conf
